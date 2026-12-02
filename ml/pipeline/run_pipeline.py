"""End-to-end inference for one inspection.

    validate -> load -> detect -> split into panels -> classify (+ UNKNOWN check, Grad-CAM)
    -> cells / affected area -> severity -> priority -> save crops, heatmaps, annotated image

Modes
    rgb      RGB image.     Arrays found by the RGB detector and split by frame lines, or single
                           panels boxed by the any-viewpoint panel detector (see _locate).
    thermal  Thermal image. Single panels found by the thermal detector.
    fusion   RGB + thermal of the SAME frame. Panels are located in the RGB image and the same
             outlines are used on the thermal image (registration.py).

Returns a JSON-serialisable dict (also written to <out>/result.json). Field names of each
panel follow backend/app/models/panel.py.

Run from the project root:
    .venv\\Scripts\\python -m ml.pipeline.run_pipeline --mode fusion --rgb a.jpg --thermal b.jpg --out out_dir
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ml.pipeline import detector, explain, severity, thermal as thermal_mod
from ml.pipeline.cell_splitter import order_quad, quad_size, smooth_share, split_array, warp
from ml.pipeline.classifiers import get_classifier
from ml.pipeline.panel_outline import refine_regions, refine_tilted
from ml.pipeline.preprocess import WEIGHTS, load_bgr, load_config, thermal_gray
from ml.pipeline.registration import align_thermal_to_rgb
from ml.pipeline.scene_gate import get_scene_gate
from ml.pipeline.validator import validate_image, validate_pair

NOT_SOLAR = {m: f"This {'RGB' if m == 'rgb' else 'thermal'} image does not appear to show solar panels. "
                "Upload an image of a solar installation." for m in ("rgb", "thermal")}

LEVEL_BGR = {"healthy": (80, 175, 76), "low": (59, 235, 255), "medium": (0, 152, 255), "high": (54, 67, 244),
             "critical": (160, 30, 130), "unknown": (158, 158, 158)}


def _rejected(message: str, validation: dict, t0: float) -> dict:
    return {"status": "rejected", "message": message, "validation": validation, "panels": [],
            "seconds": round(time.time() - t0, 2)}


def _locate(mode: str, rgb, gray, cfg: dict) -> list[dict]:
    """Panels with outline, grid position and code, in reading order."""
    band, found = cfg["detection"]["row_band"], []
    img = gray if mode == "thermal" else rgb
    h, w = img.shape[:2]
    whole = detector.Region(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32), 0.0, "image")
    if mode == "thermal":
        regions = detector.detect_thermal_panels(gray, cfg, cfg["weights"])
        # tilted boxes first, upright ones for missed panels; close-ups keep upright boxes
        if cfg["detection"].get("thermal_tilted", True) and not detector.is_closeup(regions, gray.shape):
            tilted = detector.drop_group_boxes(detector.detect_thermal_panels_obb(gray, cfg, cfg["weights"]), regions)
            regions = detector.combine_panels(tilted, regions)
        cover = sum(float(np.prod(quad_size(r.quad))) for r in regions) / float(h * w)
        if cover < cfg["detection"]["thermal_min_cover"]:      # nothing, or a few tiny stray boxes
            # Close-up photo (a few panels filling the frame) the detector missed: split the whole
            # image by its frame lines, but only if it is mostly smooth (panels), not texture.
            if smooth_share(gray) < cfg["detection"]["closeup_min_smooth"]:
                return []
            cells = split_array(gray, whole.quad, "thermal", cfg["panels"])
            regions = [detector.Region(p.quad, 0.0, "image") for p in cells]
            grid_ok = [p.grid_estimated for p in cells]      # False = no frame lines, plain tiles
        else:
            grid_ok = [True] * len(regions)
        for r, row in enumerate(detector.sort_into_rows([x.quad for x in regions], band)):
            for c, i in enumerate(row):
                found.append({"quad": regions[i].quad, "grid_row": r + 1, "grid_col": c + 1, "array": None,
                              "detection_conf": regions[i].conf, "grid_estimated": grid_ok[i],
                              "whole_image": regions[i].kind == "image"})
    else:
        # Two routes. Array route: det_rgb outlines arrays, split by frame lines (best for
        # top-down drone photos, outlines follow perspective). Panel route: det_panel boxes
        # every single panel from any viewpoint (ground, rooftop, close-up). The array route is
        # kept only when its panels and the single-panel boxes match one to one.
        arrays = detector.detect_arrays(rgb, cfg, cfg["weights"])
        singles = detector.detect_rgb_panels(rgb, cfg, cfg["weights"])
        split = [split_array(rgb, a.quad, "rgb", cfg["panels"]) for a in arrays]
        d = cfg["detection"]
        f_arr, f_one = detector.match_fraction([p.quad for x in split for p in x], [x.quad for x in singles],
                                               d["route_match_iou"])
        use_arrays = bool(arrays) and (not singles or min(f_arr, f_one) >= d["route_match_frac"])
        if not use_arrays and singles:
            if d.get("panel_refine", True):      # upright boxes -> each panel's own tilted outline
                singles, _ = refine_regions(rgb, singles)
            tilted = detector.detect_rgb_panels_obb(rgb, cfg, cfg["weights"]) if d.get("panel_tilted", True) else []
            # tilted boxes first, upright ones for missed panels; not when the tilted model is unsure of the photo
            if detector.tilted_trusted(tilted, singles, d.get("panel_tilted_min_rel_conf", 0.6)):
                tilted = detector.drop_group_boxes(tilted, singles)
                if d.get("panel_refine", True):  # rotated rectangles -> the panel's four corners
                    tilted = refine_tilted(rgb, tilted)
                singles = detector.combine_panels(tilted, singles)
            for r, row in enumerate(detector.sort_into_rows([x.quad for x in singles], band)):
                for c, i in enumerate(row):
                    found.append({"quad": singles[i].quad, "grid_row": r + 1, "grid_col": c + 1, "array": None,
                                  "detection_conf": singles[i].conf, "grid_estimated": True, "whole_image": False})
        else:
            if not arrays:          # neither detector found a panel (det_panel also covers close-ups)
                return []
            row0 = 0
            for row in detector.sort_into_rows([a.quad for a in arrays], band):
                col0 = 0
                for i in row:
                    for p in split[i]:
                        found.append({"quad": p.quad, "grid_row": row0 + p.row, "grid_col": col0 + p.col, "array": i + 1,
                                      "detection_conf": arrays[i].conf, "grid_estimated": p.grid_estimated,
                                      "whole_image": arrays[i].kind == "image"})
                    col0 += max(p.col for p in split[i])
                row0 += max(p.row for i in row for p in split[i])
    found.sort(key=lambda p: (p["grid_row"], p["grid_col"]))
    for n, p in enumerate(found, 1):
        p["panel_code"] = f"P{n:02d}"
    return found


def _crop(img, quad: np.ndarray, margin: float):
    """SQUARE panel crop with context, kept the way up it is in the photo.

    The classifiers were trained on square windows cut from the photo (about one panel plus
    its surroundings), so the panel is not stretched: the window side is the panel's long side
    plus the margin. Returns (crop, inner), inner = (x0, y0, x1, y1) of the panel in the crop."""
    q = order_quad(quad, long_first=False)
    w, h = quad_size(q)
    c, u, v = q.mean(0), (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6), (q[3] - q[0]) / max(np.linalg.norm(q[3] - q[0]), 1e-6)
    side = max(int(round(max(w, h) * (1 + 2 * margin))), 8)
    half = side / 2
    sq = np.array([c - half * u - half * v, c + half * u - half * v, c + half * u + half * v, c - half * u + half * v], np.float32)
    crop, _ = warp(img, sq, (side, side))
    x0, y0 = int(round((side - w) / 2)), int(round((side - h) / 2))
    return crop, (max(x0, 0), max(y0, 0), min(x0 + w, side), min(y0 + h, side))


def _annotate(img, panels: list[dict]) -> np.ndarray:
    out = (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img).copy()
    thick = max(2, round(max(out.shape[:2]) / 640))
    for p in panels:
        q = np.asarray(p["quad"], np.int32)
        cv2.polylines(out, [q], True, LEVEL_BGR[p["severity_level"]], thick)
        side = min(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
        if side >= 36:
            scale = min(max(side / 110, 0.35), 1.2)
            x, y = q.mean(0) - np.array([side * 0.3, -scale * 8])
            cv2.putText(out, p["panel_code"], (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(out, p["panel_code"], (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def run_inspection(mode: str, rgb_path: str | Path | None = None, thermal_path: str | Path | None = None,
                   out_dir: str | Path = "pipeline_out", progress: Callable[[str, int], None] | None = None,
                   save_images: bool = True) -> dict:
    assert mode in ("rgb", "thermal", "fusion")
    t0, cfg = time.time(), load_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda stage, pct: None)

    # ---- 1. validation
    say("validating", 5)
    validation = {}
    for m, path in (("rgb", rgb_path), ("thermal", thermal_path)):
        if m == mode or mode == "fusion":
            if path is None:
                return _rejected(f"The {m} image is missing.", validation, t0)
            validation[m] = validate_image(path, m, cfg["validation"])
            if not validation[m]["ok"]:
                return _rejected(validation[m]["message"], validation, t0)
    if mode == "fusion":
        validation["pair"] = validate_pair(validation["rgb"], validation["thermal"], cfg["validation"])
        if not validation["pair"]["ok"]:
            return _rejected(validation["pair"]["message"], validation, t0)

    # ---- 2. load / pre-process
    say("preprocessing", 10)
    rgb = load_bgr(rgb_path) if mode != "thermal" else None
    gray = thermal_gray(load_bgr(thermal_path)) if mode != "rgb" else None

    # ---- 2b. solar scene gate: the whole image must look like a solar installation; the panel
    # detector alone boxes rectangle-like things in any picture (portraits, buildings, art)
    gcfg = cfg.get("scene_gate", {})
    gate = get_scene_gate(str(WEIGHTS / gcfg["weights"])) if gcfg.get("enabled") else None
    if gate is not None:
        for m, img in (("rgb", rgb), ("thermal", gray)):
            if img is None:
                continue
            g = gate.check(img, m, gcfg.get("margin", 0.0))
            validation[m]["scene_gate"] = g
            validation[m]["checks"].append({"name": "solar_content", "ok": g["ok"],
                                            "message": "" if g["ok"] else NOT_SOLAR[m]})
            if not g["ok"]:
                validation[m]["ok"], validation[m]["message"] = False, NOT_SOLAR[m]
                return _rejected(NOT_SOLAR[m], validation, t0)

    if mode == "fusion":
        gray = align_thermal_to_rgb(gray, rgb.shape)

    # ---- 3-4. detection, panels, numbering
    say("detecting", 25)
    panels = _locate(mode, rgb, gray, cfg)
    if not panels:
        return _rejected("No solar panels found in this image.", validation, t0)
    truncated = len(panels) > cfg["panels"]["max_panels"]
    panels = panels[:cfg["panels"]["max_panels"]]

    margin = cfg["panels"]["crop_margin"]
    crops_rgb = [_crop(rgb, p["quad"], margin) for p in panels] if rgb is not None else None
    crops_th = [_crop(gray, p["quad"], margin) for p in panels] if gray is not None else None

    # ---- 5-8. classification, open-set check, Grad-CAM
    say("classifying", 50)
    clf = get_classifier(mode, tuple(sorted(cfg["weights"].items())))
    preds = clf.predict([c for c, _ in crops_rgb] if crops_rgb else None, [c for c, _ in crops_th] if crops_th else None)
    # No detector found panels and the whole image was split. Reject only if the split found no
    # frame-line grid either (plain tiles) and every tile looks unlike any panel: then the image
    # most likely shows no panels. A clean grid = real panels; they are kept (UNKNOWN if unfamiliar).
    if all(p["whole_image"] and not p["grid_estimated"] for p in panels) and             all(pr["is_unknown"] and "unlike" in pr["unknown_reason"] for pr in preds):
        return _rejected("No solar panels found in this image.", validation, t0)
    # A thermal image below the smallest common drone thermal camera (320 x 256) is usually a
    # resized thumbnail: hot spots are only a few blurred pixels, so no condition is reported.
    if mode == "thermal" and min(gray.shape[:2]) < cfg["panels"]["thermal_min_short_side"]:
        for pr in preds:
            pr["is_unknown"] = True
            pr["unknown_reason"] = "image resolution too low"

    # ---- cells, severity
    say("scoring", 80)
    grid, cam_thr = tuple(cfg["cells"]["default_grid"]), cfg["cells"]["gradcam_cell_threshold"]
    for d in ("crops", "gradcam"):
        (out / d).mkdir(exist_ok=True)
    results = []
    for i, (p, pr) in enumerate(zip(panels, preds)):
        ref_crop, inner = (crops_rgb or crops_th)[i]
        size = (ref_crop.shape[1], ref_crop.shape[0])
        if mode == "fusion":      # one map for the cells: each branch weighted by its attention weight
            cam = pr["alpha"]["rgb"] * pr["cams"]["rgb"] + pr["alpha"]["thermal"] * pr["cams"]["thermal"]
            cam = cam / max(float(cam.max()), 1e-8)
        else:
            cam = pr["cams"][mode]
        means = explain.cell_means(cam, inner, size, grid)
        faulty = not pr["is_unknown"] and pr["class"] != "normal"
        cells, area = explain.affected_cells(means, cam_thr) if faulty else ([], 0.0)
        contrast = factor = None
        if gray is not None:
            x0, y0, x1, y1 = crops_th[i][1]
            contrast = thermal_mod.thermal_contrast(crops_th[i][0][y0:y1, x0:x1], grid)
            factor = thermal_mod.thermal_factor(contrast, cfg["severity"]["thermal_contrast_max"])
        if pr["is_unknown"]:
            score, level = 0.0, "unknown"
        else:
            score = severity.severity_score(pr["class"], area, factor, cfg["severity"])
            level = severity.severity_level(score, pr["class"], cfg["severity"])
        item = {
            "panel_code": p["panel_code"], "grid_row": p["grid_row"], "grid_col": p["grid_col"], "array": p["array"],
            "quad": np.round(p["quad"], 1).tolist(), "detection_conf": round(p["detection_conf"], 4),
            "grid_estimated": p["grid_estimated"],
            "bbox_rgb_json": {"quad": np.round(p["quad"], 1).tolist()} if rgb is not None else None,
            "bbox_thermal_json": {"quad": np.round(p["quad"], 1).tolist()} if gray is not None else None,
            "predicted_class": "unknown" if pr["is_unknown"] else pr["class"], "model_class": pr["class"],
            "confidence": round(pr["confidence"], 4), "is_unknown": pr["is_unknown"],
            "unknown_reason": pr["unknown_reason"] or None, "feature_distance": round(pr["distance"], 3),
            "probabilities_json": {k: round(v, 4) for k, v in pr["probabilities"].items()},
            "severity_score": score, "severity_level": level, "delta_t": None,
            "thermal_contrast": None if contrast is None else round(contrast, 1),
            "thermal_factor": None if factor is None else round(factor, 3),
            "affected_area": round(area, 4), "affected_cells_json": cells,
            "cell_grid": list(means.shape),
            "fusion_alpha_rgb": None if pr["alpha"] is None else round(pr["alpha"]["rgb"], 4),
            "fusion_alpha_thermal": None if pr["alpha"] is None else round(pr["alpha"]["thermal"], 4),
            "recommendation": severity.recommendation(pr["class"], level, pr["is_unknown"]),
            "crop_rgb_path": None, "crop_thermal_path": None, "gradcam_rgb_path": None, "gradcam_thermal_path": None,
            "cells_path": None,
        }
        if save_images:
            code = p["panel_code"]
            for m, crops in (("rgb", crops_rgb), ("thermal", crops_th)):
                if crops is None:
                    continue
                item[f"crop_{m}_path"] = f"crops/{code}_{m}.jpg"
                cv2.imwrite(str(out / item[f"crop_{m}_path"]), crops[i][0])
                item[f"gradcam_{m}_path"] = f"gradcam/{code}_{m}.jpg"
                cv2.imwrite(str(out / item[f"gradcam_{m}_path"]), explain.overlay(crops[i][0], pr["cams_fine"][m]))
            item["cells_path"] = f"gradcam/{code}_cells.jpg"
            cv2.imwrite(str(out / item["cells_path"]),
                        explain.draw_cells(ref_crop, inner, means if faulty else np.zeros_like(means), cam_thr))
        results.append(item)

    severity.add_priority(results, cfg["priority"])

    # ---- annotated images and summary
    say("rendering", 92)
    annotated = {}
    for m, img in (("rgb", rgb), ("thermal", gray)):
        if img is not None:
            annotated[m] = f"annotated_{m}.jpg"
            cv2.imwrite(str(out / annotated[m]), _annotate(img, results))
    healthy = sum(r["predicted_class"] == "normal" for r in results)
    ranked = sorted((r for r in results if r["priority_score"] > 0), key=lambda r: -r["priority_score"])
    result = {
        "status": "done", "message": "", "mode": mode, "model_version": clf.version,
        "validation": validation, "annotated": annotated,
        "summary": {
            "total_panels": len(results), "healthy_count": healthy,
            "health_score": round(100 * healthy / len(results), 1),
            "unknown_count": sum(r["is_unknown"] for r in results),
            "class_counts": dict(Counter(r["predicted_class"] for r in results)),
            "level_counts": dict(Counter(r["severity_level"] for r in results)),
            "panels_from_fallback_tiling": sum(not r["grid_estimated"] for r in results),
            "truncated": truncated,
            "priority_order": [r["panel_code"] for r in ranked],
            "manual_inspection": [r["panel_code"] for r in results if r["is_unknown"]],
        },
        "notes": [
            "delta_t is not available: thermal severity uses an intensity contrast proxy." if gray is not None else None,
            "Fusion assumes the RGB and thermal images show the same frame." if mode == "fusion" else None,
            "Priority excludes the history bonuses (added by the backend).",
        ],
        "panels": results, "seconds": round(time.time() - t0, 2),
    }
    result["notes"] = [n for n in result["notes"] if n]
    (out / "result.json").write_text(json.dumps(result, indent=2))
    say("done", 100)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rgb", "thermal", "fusion"], required=True)
    ap.add_argument("--rgb")
    ap.add_argument("--thermal")
    ap.add_argument("--out", default="pipeline_out")
    a = ap.parse_args()
    res = run_inspection(a.mode, a.rgb, a.thermal, a.out, progress=lambda s, p: print(f"[{p:3d}%] {s}", flush=True))
    if res["status"] != "done":
        print(f"REJECTED: {res['message']}")
        return
    print(json.dumps(res["summary"], indent=2))
    print(f"{res['seconds']} s -> {Path(a.out) / 'result.json'}")


if __name__ == "__main__":
    main()
