"""Build the SINGLE-PANEL detection dataset (YOLO boxes, one class "panel").

The first RGB detector (det_rgb) outlines whole panel arrays in top-down drone photos and
cannot find single panels in ground-level, rooftop or close-up photos. This set teaches a
second detector to box every single panel, from any viewpoint:

    rf_solarseg  Roboflow solar-qn4xn/solarseg-cz0zc v1 (CC BY 4.0): one box per panel, many
                 viewpoints. Uploader's splits kept (no original image is in two splits).
                 Only one copy of each original is kept from the augmented train split.
    rf_guangfu   Roboflow 11111-80zcy/guangfu-eg5m7 v1 (CC BY 4.0): only the "panel" class;
                 images without a panel label are dropped. The uploader's splits share
                 originals, so the images are re-split by original.
    DM-PV        top-down drone scenes; boxes come from our own array detector + frame-line
                 split (pseudo-labels), only scenes where every array split cleanly.
                 Same scene split as every other DM-PV set.

Both downloads passed ml/data_prep/check_download.py and a Windows Defender scan (18 Nov 2026).

Output: ml/data/processed/det_panel/{images,labels}/{train,val,test}, data.yaml, summary.json

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_panel_det
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter

import cv2
import numpy as np

from ml.data_prep import dmpv
from ml.data_prep.sources import PROCESSED, RAW, ROOT

OUT = PROCESSED / "det_panel"
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}
DMPV_SCENES = {"train": 700, "val": 120, "test": 120}


def to_boxes(lines: list[str], keep: set[str] | None) -> list[tuple[float, float, float, float]]:
    """YOLO box or polygon lines -> boxes (cx, cy, w, h), only the classes in ``keep``."""
    out = []
    for line in lines:
        p = line.split()
        if len(p) < 5 or (keep is not None and p[0] not in keep):
            continue
        v = np.array([float(x) for x in p[1:]])
        if len(v) == 4:
            cx, cy, w, h = v
        else:
            xy = v.reshape(-1, 2).clip(0, 1)
            (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        if w > 0.005 and h > 0.005:
            out.append((cx, cy, w, h))
    return out


def write(split: str, name: str, src, boxes, counts) -> None:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    if isinstance(src, np.ndarray):
        cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), src, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        shutil.copy2(src, OUT / "images" / split / f"{name}{src.suffix.lower()}")
    (OUT / "labels" / split / f"{name}.txt").write_text(
        "\n".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes))
    counts[split]["images"] += 1
    counts[split]["panels"] += len(boxes)


def stem(path) -> str:
    return path.name.split(".rf.")[0]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: Counter() for s in ("train", "val", "test")}
    per_source = Counter()

    # ---- solarseg: keep uploader splits, one copy per original
    base = RAW / "roboflow" / "rf_solarseg"
    for s, split in SPLIT_MAP.items():
        seen = set()
        for img in sorted((base / s / "images").iterdir()):
            if stem(img) in seen:
                continue
            seen.add(stem(img))
            boxes = to_boxes((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
            if boxes:
                write(split, f"solarseg_{len(seen):05d}_{s}", img, boxes, counts)
                per_source[f"solarseg_{split}"] += 1

    # ---- guangfu: panel class only, re-split by original
    base = RAW / "roboflow" / "rf_guangfu"
    groups: dict[str, list] = {}
    for s in SPLIT_MAP:
        for img in sorted((base / s / "images").iterdir()):
            boxes = to_boxes((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), {"3"})
            if boxes:
                groups.setdefault(stem(img), []).append((img, boxes))
    for g, items in groups.items():
        u = int(hashlib.md5(f"guangfu:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "test" if u < 0.12 else "val" if u < 0.24 else "train"
        for img, boxes in items[:1] if split != "train" else items[:2]:   # at most 2 augmented copies
            write(split, f"guangfu_{sum(per_source.values()):06d}", img, boxes, counts)
            per_source[f"guangfu_{split}"] += 1

    # ---- DM-PV pseudo-labels from the array detector + frame-line split
    from ml.pipeline.preprocess import load_bgr, load_config
    from ml.pipeline.run_pipeline import _locate
    cfg = load_config()
    rng = random.Random(0)
    scenes = sorted(l.stem for l in (dmpv.base() / "labels").glob("*.txt")
                    if (dmpv.base() / "images_vis" / f"{l.stem}.jpg").exists())
    rng.shuffle(scenes)
    taken = Counter()
    for sc in scenes:
        split = dmpv.fixed_split(sc)
        if taken[split] >= DMPV_SCENES[split]:
            continue
        img = load_bgr(dmpv.base() / "images_vis" / f"{sc}.jpg")
        panels = _locate("rgb", img, None, cfg)
        if not panels or not all(p["grid_estimated"] and not p["whole_image"] for p in panels):
            continue
        H, W = img.shape[:2]
        boxes = []
        for p in panels:
            q = p["quad"]
            x0, y0 = q.min(0).clip(0)
            x1, y1 = q.max(0)
            x1, y1 = min(x1, W), min(y1, H)
            boxes.append(((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
        write(split, f"dmpv_{sc}", dmpv.base() / "images_vis" / f"{sc}.jpg", boxes, counts)
        taken[split] += 1
        per_source[f"dmpv_{split}"] += 1

    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: panel\n")
    summary = {"task": "detect", "class": "panel", "splits": {s: dict(c) for s, c in counts.items()},
               "per_source": dict(sorted(per_source.items())),
               "sources": ["Roboflow solar-qn4xn/solarseg-cz0zc v1, CC BY 4.0",
                           "Roboflow 11111-80zcy/guangfu-eg5m7 v1, CC BY 4.0 (panel class only)",
                           "DM-PV scenes with pseudo-labels from det_rgb + frame-line split"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
