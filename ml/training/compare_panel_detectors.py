"""Compare single-panel detectors on held-out photos (det_panel_obb test split).

    upright   det_panel (upright boxes), used as they are
    refined   det_panel + panel_outline.refine_regions (tilted outlines found from the image)
    obb       det_panel_obb (YOLO11s-OBB, tilted boxes predicted directly)
    combined  obb (minus boxes over a whole row, drop_group_boxes) + refined upright boxes for
              panels obb missed (detector.combine_panels)
    combined_corners  as combined, tilted boxes snapped to the panel's four corners (refine_tilted)

Per source of the test split:
    tilted sources (panelpoly, guangfu, dmpv): the labels are real rotated rectangles; a
        prediction matches a label when their POLYGON IoU >= 0.5, so the angle counts.
    solarseg: its labels are upright boxes (no angle); predictions are compared by their
        upright bounding boxes, which checks that panels are still FOUND in all kinds of photos.

Reports precision, recall, F1 and mean IoU of the matches.
Output: ml/weights/det_panel_obb/compare.json

Run from the project root:
    .venv\\Scripts\\python -m ml.training.compare_panel_detectors
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ml.pipeline import detector
from ml.pipeline.panel_outline import refine_regions, refine_tilted
from ml.pipeline.preprocess import load_bgr, load_config

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "ml" / "data" / "processed" / "det_panel_obb"
OUT = ROOT / "ml" / "weights" / "det_panel_obb"


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = cv2.convexHull(a.astype(np.float32)), cv2.convexHull(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return float(inter / max(cv2.contourArea(a) + cv2.contourArea(b) - inter, 1e-6))


def upright(q: np.ndarray) -> np.ndarray:
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def match(preds: list, gts: list, thr: float = 0.5) -> tuple[int, list[float]]:
    """Greedy one-to-one matching by IoU. Returns (true positives, IoUs of the matches)."""
    if not preds or not gts:
        return 0, []
    m = np.array([[poly_iou(p, g) for g in gts] for p in preds])
    tp, ious = 0, []
    while m.size and m.max() >= thr:
        i, j = np.unravel_index(m.argmax(), m.shape)
        tp += 1
        ious.append(float(m[i, j]))
        m[i, :] = -1
        m[:, j] = -1
    return tp, ious


def main() -> None:
    cfg = load_config()
    stats = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "pred": 0, "gt": 0, "ious": []}))
    for img_path in sorted((D / "images" / "test").iterdir()):
        src = img_path.name.split("_")[0]
        img = load_bgr(img_path)
        H, W = img.shape[:2]
        gts = [np.array(l.split()[1:], float).reshape(4, 2) * [W, H]
               for l in (D / "labels" / "test" / f"{img_path.stem}.txt").read_text().splitlines()]
        boxes = detector.detect_rgb_panels(img, cfg, cfg["weights"])
        refined = refine_regions(img, boxes)[0]
        tilted = detector.detect_rgb_panels_obb(img, cfg, cfg["weights"])
        kept = detector.drop_group_boxes(tilted, refined)
        methods = {
            "upright": [np.asarray(b.quad, np.float32) for b in boxes],
            "refined": [np.asarray(r.quad, np.float32) for r in refined],
            "obb": [r.quad for r in tilted],
            "combined": [np.asarray(r.quad, np.float32) for r in detector.combine_panels(kept, refined)],
            "combined_corners": [np.asarray(r.quad, np.float32)
                                 for r in detector.combine_panels(refine_tilted(img, kept), refined)],
        }
        for name, preds in methods.items():
            if src == "solarseg":                                  # upright labels: compare upright boxes
                p, g = [upright(q) for q in preds], [upright(q) for q in gts]
            else:
                p, g = preds, gts
            tp, ious = match(p, g)
            s = stats[src][name]
            s["tp"] += tp
            s["pred"] += len(p)
            s["gt"] += len(g)
            s["ious"] += ious
    report = {}
    for src, ms in stats.items():
        report[src] = {}
        for name, s in ms.items():
            P = s["tp"] / max(s["pred"], 1)
            R = s["tp"] / max(s["gt"], 1)
            report[src][name] = {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / max(P + R, 1e-9), 3),
                                 "mean_iou_matched": round(float(np.mean(s["ious"])), 3) if s["ious"] else None,
                                 "panels": s["gt"]}
    report["note"] = ("solarseg labels are upright boxes: compared by upright bounding boxes (finding panels); "
                      "the other sources are compared by polygon IoU (angle counts). IoU threshold 0.5.")
    (OUT / "compare.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
