"""Whole-panel THERMAL classifier crops with HUMAN fault labels, from many cameras / palettes.

The thermal fault datasets (rf_infrared_pv, rf_edivision, dji123) box the FAULTS in drone
thermal photos, not the panels. Until now only a small window around each fault box was used
(build_cls_datasets.py); every other panel in those photos was never seen. Here:

  1. the thermal panel detector (det_thermal2) boxes every panel in each photo;
  2. a panel that holds a labelled fault (overlap >= 50% of the smaller box) gets that fault's
     class through ml/configs/classes.yaml (diode / bypass / string -> hotspot, shelter / shade
     -> shading, crack -> physical_damage, ...);
  3. a panel touching NO labelled box is "normal": the annotators marked the faults in that
     photo, so the other panels are healthy (a fault they missed would be mislabelled);
  4. panels touching a held-out label (PID, glare: kept for testing the UNKNOWN check), an
     unmapped label, or two different classes are skipped, as are panels cut by the border.

Crops are cut like the pipeline does it (gray thermal_gray image, run_pipeline._crop).
Splits: a photo already used by thermal_cls keeps that split (manifest.csv); other photos get
a split from a hash of the original image name (Roboflow augmented copies share it), and only
one copy of each original is used. The user's uploaded thermal images are skipped (hash check).

Output: ml/data/processed/thermal_panel_cls/{train,val,test}/<class>/*.jpg + summary.json

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_thermal_panels
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from ml.data_prep.build_cls_datasets import load_holdout, load_label_map, map_label, rf_stem
from ml.data_prep.sources import LOCAL, PROCESSED, RAW, ROOT
from ml.pipeline.preprocess import gray3, load_bgr, thermal_gray
from ml.pipeline.run_pipeline import _crop

OUT = PROCESSED / "thermal_panel_cls"
SOURCES = {"rf_infrared_pv": RAW / "roboflow" / "rf_infrared_pv",
           "rf_edivision": RAW / "roboflow" / "rf_edivision",
           "dji123": LOCAL["dji123"]}
CAP = {"train": 6000, "val": 1000, "test": 1000}       # per class and split (trimmed at the end)
NORMAL_PER_IMAGE = 3                                    # healthy panels taken from one photo
SIZE = 224


def names_of(base: Path) -> list[str]:
    for y in base.rglob("data.yaml"):
        n = yaml.safe_load(y.read_text())["names"]
        return list(n.values()) if isinstance(n, dict) else list(n)
    raise FileNotFoundError(base)


def label_boxes(path: Path, names: list[str]) -> list[tuple[str, np.ndarray]]:
    """YOLO box / polygon lines -> (label, [x0, y0, x1, y1] normalised)."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        v = np.array([float(x) for x in p[1:]])
        if len(v) == 4:
            cx, cy, w, h = v
            b = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        else:
            xy = v.reshape(-1, 2)
            b = np.array([*xy.min(0), *xy.max(0)])
        out.append((names[int(p[0])], b.clip(0, 1)))
    return out


def ahash(gray: np.ndarray) -> np.ndarray:
    s = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    return (s > s.mean()).flatten()


def main() -> None:
    from ultralytics import YOLO
    if OUT.exists():
        shutil.rmtree(OUT)
    _, remap = load_label_map()
    holdout = load_holdout()
    det = YOLO(str(ROOT / "ml" / "weights" / "det_thermal2" / "best.pt"))
    known_split = {}
    with open(PROCESSED / "thermal_cls" / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] in SOURCES:
                known_split[(r["source"], rf_stem(Path(r["source_image"])))] = r["split"]
    uploads = [ahash(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
               for p in (ROOT / "backend" / "storage" / "inspections").glob("*/input/thermal.jpg")]
    stats, written = Counter(), defaultdict(list)            # (split, class) -> written files
    rng = random.Random(0)
    normal_cap = {s: c // len(SOURCES) + 1 for s, c in CAP.items()}   # per source, so no source dominates
    for src, base in SOURCES.items():
        names = names_of(base)
        seen: set[str] = set()
        for img in sorted(base.rglob("images/*.jpg")):
            stem = rf_stem(img)
            if stem in seen:
                continue
            seen.add(stem)
            labels = label_boxes(img.parent.parent / "labels" / f"{img.stem}.txt", names)
            if not labels:
                stats[f"{src}_no_labels"] += 1
                continue
            g = thermal_gray(load_bgr(img))
            if any((ahash(g) != u).mean() < 0.06 for u in uploads):
                stats["uploads_skipped"] += 1
                continue
            split = known_split.get((src, stem))
            if split is None:
                u = int(hashlib.md5(f"{src}:{stem}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                split = "test" if u < 0.15 else "val" if u < 0.30 else "train"
            H, W = g.shape
            n_normal = 0
            r = det.predict(gray3(g), imgsz=640, conf=0.4, iou=0.5, max_det=1000, verbose=False)[0]
            lab = [(map_label(n, remap) if n.strip().lower() not in holdout else "HOLDOUT", b * [W, H, W, H]) for n, b in labels]
            boxes = r.boxes.xyxy.cpu().numpy()
            boxes = boxes[rng.sample(range(len(boxes)), len(boxes))] if len(boxes) else boxes
            for x0, y0, x1, y1 in boxes:
                if min(x1 - x0, y1 - y0) < 16 or x0 < 2 or y0 < 2 or x1 > W - 2 or y1 > H - 2:
                    continue
                pa = (x1 - x0) * (y1 - y0)
                hit, touch = set(), False
                for cls, (a0, b0, a1, b1) in lab:
                    iw, ih = min(x1, a1) - max(x0, a0), min(y1, b1) - max(y0, b0)
                    if iw <= 0 or ih <= 0:
                        continue
                    touch = True
                    if iw * ih / max(min(pa, (a1 - a0) * (b1 - b0)), 1) >= 0.5:
                        hit.add(cls)
                if not touch:
                    if n_normal >= NORMAL_PER_IMAGE or stats[f"{src}_{split}_normal"] >= normal_cap[split]:
                        continue
                    n_normal += 1
                    cls = "normal"
                elif len(hit) == 1 and None not in hit and "HOLDOUT" not in hit:
                    cls = hit.pop()
                else:
                    stats["panels_skipped_ambiguous"] += 1
                    continue
                q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                crop, _ = _crop(g, q, 0.10)
                dest = OUT / split / cls / f"{src}_{len(seen):05d}_{int(x0)}_{int(y0)}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dest), cv2.resize(crop, (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 95])
                written[(split, cls)].append(dest)
                stats[f"{src}_{cls}"] += 1
                stats[f"{src}_{split}_{cls}"] += 1
        print(src, {k: v for k, v in stats.items() if k.startswith(src) and k.count("_") <= 2}, flush=True)
    counts = {s: Counter() for s in CAP}
    for (split, cls), files in sorted(written.items()):
        rng.shuffle(files)
        for f in files[CAP[split]:]:                    # trim to the cap, at random
            f.unlink()
        counts[split][cls] = min(len(files), CAP[split])
    summary = {"splits": {s: dict(c) for s, c in counts.items()}, "panels_found": dict(stats),
               "cap_per_class_split": CAP, "sources": list(SOURCES),
               "labels": "fault boxes by the dataset authors (classes.yaml remap); normal = touches no labelled box"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
