"""Build the SINGLE-PANEL detection dataset with TILTED boxes (YOLO OBB, one class "panel").

det_panel (build_panel_det.py) learnt upright boxes. In oblique photos (rooftop, ground,
tilted drone) panels are rotated, and the upright box around one panel also covers parts of
2-3 neighbours. An oriented-box (OBB) detector predicts each panel's own rotated rectangle.

Same sources and the same train / val / test split as det_panel, but every label is a rotated
rectangle (the minimum-area rectangle of the panel's outline, measured in pixels):

    rf_solarseg  Roboflow solar-qn4xn/solarseg-cz0zc v1 (CC BY 4.0): a polygon per panel.
    rf_guangfu   Roboflow 11111-80zcy/guangfu-eg5m7 v1 (CC BY 4.0), "panel" class: most labels
                 are upright boxes, which give no angle (an upright box around a tilted panel
                 would teach the wrong angle). Only images where EVERY panel is a polygon are used.
    DM-PV        top-down drone scenes; four-corner outlines from our array detector +
                 frame-line split (pseudo-labels), only scenes where every array split cleanly.
    rf_panel_poly Roboflow kharrats-workspace/solar-panels-segmentation-ndfoy v4 (CC BY 4.0):
                 oblique rooftop / close-up photos, a TILTED outline per panel (65% of panels
                 tilted; the only large source with real panel angles). The uploader put every
                 image in train, so it is split here 70 / 15 / 15 by groups of near-duplicate
                 photos (perceptual hash), so no duplicate is in two splits. Polygons with fewer
                 than 4 points are skipped. Passed check_download.py and Windows Defender (21 Nov 2026).

Note: solarseg's polygons are almost all UPRIGHT rectangles (its val / test are 100% upright),
so solarseg teaches where panels are but not their angle; the angle comes from rf_panel_poly,
guangfu and (for top-down views) DM-PV.

Label line: 0 x1 y1 x2 y2 x3 y3 x4 y4 (corners, normalised), the Ultralytics OBB format.

Output: ml/data/processed/det_panel_obb/{images,labels}/{train,val,test}, data.yaml, summary.json,
        docs/figures/panel_obb_samples.jpg (labels drawn on random training images)

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_panel_obb
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter

import cv2
import numpy as np
from PIL import Image

from ml.data_prep import dmpv
from ml.data_prep.build_panel_det import DMPV_SCENES, SPLIT_MAP, stem
from ml.data_prep.sources import PROCESSED, RAW, ROOT

OUT = PROCESSED / "det_panel_obb"


def rect_of(points_px: np.ndarray) -> np.ndarray | None:
    """Minimum-area rotated rectangle (4 corners, pixels) of an outline, or None if tiny."""
    (cx, cy), (w, h), a = cv2.minAreaRect(points_px.astype(np.float32))
    if min(w, h) < 3:
        return None
    return cv2.boxPoints(((cx, cy), (w, h), a))


def ahash(path) -> np.ndarray:
    g = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (16, 16), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()


def duplicate_groups(paths: list, max_dist: float = 0.06) -> list[int]:
    """Group id per image: images whose perceptual hashes differ in < max_dist of bits share a group."""
    h = np.array([ahash(p) for p in paths])
    d = (h[:, None, :] != h[None, :, :]).mean(2)
    parent = list(range(len(paths)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.where(np.triu(d < max_dist, 1))):
        parent[root(i)] = root(j)
    return [root(i) for i in range(len(paths))]


def polygons(lines: list[str], keep: set[str] | None) -> tuple[list[np.ndarray], bool]:
    """Polygon label lines -> list of normalised point arrays; also says whether any kept
    label was only an upright box (no angle information)."""
    out, had_box = [], False
    for line in lines:
        p = line.split()
        if len(p) < 5 or (keep is not None and p[0] not in keep):
            continue
        v = np.array([float(x) for x in p[1:]])
        if len(v) == 4:
            had_box = True
            continue
        out.append(v.reshape(-1, 2).clip(0, 1))
    return out, had_box


def write(split: str, name: str, src, rects_px: list[np.ndarray], size: tuple[int, int], counts) -> None:
    W, H = size
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, OUT / "images" / split / f"{name}{src.suffix.lower()}")
    lines = []
    for r in rects_px:
        n = (r / [W, H]).clip(0, 1)
        lines.append("0 " + " ".join(f"{x:.6f}" for x in n.flatten()))
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
    counts[split]["images"] += 1
    counts[split]["panels"] += len(rects_px)


def from_polys(img, polys) -> tuple[list[np.ndarray], tuple[int, int]]:
    W, H = Image.open(img).size
    rects = [r for r in (rect_of(p * [W, H]) for p in polys) if r is not None]
    return rects, (W, H)


def sample_sheet(n: int = 12) -> None:
    files = sorted((OUT / "images" / "train").iterdir())
    random.Random(1).shuffle(files)
    tiles = []
    for f in files[:n]:
        img = cv2.imread(str(f))
        H, W = img.shape[:2]
        for line in (OUT / "labels" / "train" / f"{f.stem}.txt").read_text().splitlines():
            q = (np.array(line.split()[1:], float).reshape(4, 2) * [W, H]).astype(np.int32)
            cv2.polylines(img, [q], True, (0, 255, 0), max(2, round(max(H, W) / 400)))
        s = 300 / max(H, W)
        img = cv2.resize(img, (int(W * s), int(H * s)))
        tiles.append(cv2.copyMakeBorder(img, 0, 300 - img.shape[0], 0, 300 - img.shape[1], cv2.BORDER_CONSTANT))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(ROOT / "docs" / "figures" / "panel_obb_samples.jpg"), np.vstack(rows))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: Counter() for s in ("train", "val", "test")}
    per_source, skipped = Counter(), Counter()

    # ---- solarseg: uploader splits, one copy per original (as det_panel)
    base = RAW / "roboflow" / "rf_solarseg"
    for s, split in SPLIT_MAP.items():
        seen = set()
        for img in sorted((base / s / "images").iterdir()):
            if stem(img) in seen:
                continue
            seen.add(stem(img))
            polys, _ = polygons((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
            rects, size = from_polys(img, polys)
            if rects:
                write(split, f"solarseg_{len(seen):05d}_{s}", img, rects, size, counts)
                per_source[f"solarseg_{split}"] += 1

    # ---- guangfu: panel class, polygon-only images, re-split by original (as det_panel)
    base = RAW / "roboflow" / "rf_guangfu"
    groups: dict[str, list] = {}
    for s in SPLIT_MAP:
        for img in sorted((base / s / "images").iterdir()):
            polys, had_box = polygons((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), {"3"})
            if had_box:
                skipped["guangfu_box_labels"] += 1
            elif polys:
                groups.setdefault(stem(img), []).append((img, polys))
    for g, items in groups.items():
        u = int(hashlib.md5(f"guangfu:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "test" if u < 0.12 else "val" if u < 0.24 else "train"
        for img, polys in items[:1] if split != "train" else items[:2]:
            rects, size = from_polys(img, polys)
            if rects:
                write(split, f"guangfu_{sum(per_source.values()):06d}", img, rects, size, counts)
                per_source[f"guangfu_{split}"] += 1

    # ---- rf_panel_poly: real tilted outlines; split 70 / 15 / 15 by near-duplicate group
    base = RAW / "roboflow" / "rf_panel_poly"
    imgs = sorted(base.rglob("images/*.jpg"))
    groups = duplicate_groups(imgs)
    for img, g in zip(imgs, groups):
        u = int(hashlib.md5(f"panelpoly:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "test" if u < 0.15 else "val" if u < 0.30 else "train"
        polys, _ = polygons((img.parent.parent / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
        polys = [q for q in polys if len(q) >= 4]
        if len(polys) == 0:
            skipped["panelpoly_no_4pt_polygons"] += 1
            continue
        rects, size = from_polys(img, polys)
        if rects:
            write(split, f"panelpoly_{stem(img)[:40].replace(' ', '_')}_{groups.index(g)}_{imgs.index(img)}", img, rects, size, counts)
            per_source[f"panelpoly_{split}"] += 1

    # ---- DM-PV: four-corner outlines from the array detector + frame-line split
    from ml.pipeline.preprocess import load_bgr, load_config
    from ml.pipeline.run_pipeline import _locate
    cfg = load_config()
    cfg["detection"]["panel_refine"] = False
    rng = random.Random(0)
    scenes = sorted(l.stem for l in (dmpv.base() / "labels").glob("*.txt")
                    if (dmpv.base() / "images_vis" / f"{l.stem}.jpg").exists())
    rng.shuffle(scenes)
    taken = Counter()
    for sc in scenes:
        split = dmpv.fixed_split(sc)
        if taken[split] >= DMPV_SCENES[split]:
            continue
        src = dmpv.base() / "images_vis" / f"{sc}.jpg"
        img = load_bgr(src)
        panels = _locate("rgb", img, None, cfg)
        if not panels or not all(p["grid_estimated"] and not p["whole_image"] and p["array"] for p in panels):
            continue
        H, W = img.shape[:2]
        rects = [r for r in (rect_of(np.asarray(p["quad"])) for p in panels) if r is not None]
        write(split, f"dmpv_{sc}", src, rects, (W, H), counts)
        taken[split] += 1
        per_source[f"dmpv_{split}"] += 1

    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: panel\n")
    summary = {"task": "obb", "class": "panel", "splits": {s: dict(c) for s, c in counts.items()},
               "per_source": dict(sorted(per_source.items())), "skipped": dict(skipped),
               "label": "minimum-area rotated rectangle of each panel outline, corners normalised",
               "sources": ["Roboflow solar-qn4xn/solarseg-cz0zc v1, CC BY 4.0 (polygons)",
                           "Roboflow 11111-80zcy/guangfu-eg5m7 v1, CC BY 4.0 (panel class, polygon-only images)",
                           "DM-PV scenes, outlines from det_rgb + frame-line split",
                           "Roboflow kharrats-workspace/solar-panels-segmentation-ndfoy v4, CC BY 4.0 (tilted polygons)"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    sample_sheet()
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
