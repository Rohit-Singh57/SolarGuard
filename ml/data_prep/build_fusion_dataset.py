"""Build the paired RGB + thermal dataset for the fusion model from DM-PV.

For every DM-PV defect window (see dmpv.py) the SAME window is cropped from the RGB image and
the thermal image of the scene, giving one aligned pair per sample:

    ml/data/processed/fusion_cls/<split>/<class>/<id>_rgb.jpg
    ml/data/processed/fusion_cls/<split>/<class>/<id>_thermal.jpg   (grayscale, like thermal_cls)
    ml/data/processed/fusion_cls/manifest.csv, summary.json

Classes: hotspot, soiled, shading (the classes DM-PV labels) plus derived "normal" windows:
panel regions with no labelled box nearby (see add_normal_windows). Splits use
dmpv.fixed_split, the same assignment used for DM-PV crops inside rgb_cls and thermal_cls.

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_fusion_dataset
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

from ml.data_prep import dmpv
from ml.data_prep.build_cls_datasets import crop_window, load_label_map, map_label, rects_overlap
from ml.data_prep.sources import PROCESSED, ROOT

OUT = PROCESSED / "fusion_cls"

# --- derived "normal" pairs -------------------------------------------------------------
# DM-PV labels only defects. Without paired normal examples a fusion model would never see a
# healthy panel with both images. A window counts as normal when it lies on a panel (blue in
# the RGB photo AND warm in the thermal photo) and stays clear of every labelled box.
NORMAL_PER_SCENE = 2
NORMAL_MAX = 2400
NORMAL_CLEARANCE_PX = 24     # minimum gap between a normal window and any labelled box
PANEL_COVERAGE = 0.80        # share of the window that must look like panel in each image
NORMAL_LABEL = "derived: no annotated defect"


def _coverage(mask: np.ndarray, size: int, stride: int) -> np.ndarray:
    """Share of True pixels in every size x size window on a stride grid (integral image)."""
    ii = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys = np.arange(0, mask.shape[0] - size + 1, stride)
    xs = np.arange(0, mask.shape[1] - size + 1, stride)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return (ii[Y + size, X + size] - ii[Y, X + size] - ii[Y + size, X] + ii[Y, X]) / size ** 2


def add_normal_windows(rows: list, counts) -> int:
    rng = random.Random(42)
    names, size, stride = dmpv.class_names(), dmpv.CONTEXT_PX, dmpv.CONTEXT_PX // 2
    labels = sorted((dmpv.base() / "labels").glob("*.txt"))
    rng.shuffle(labels)
    made = 0
    for lbl in labels:
        if made >= NORMAL_MAX:
            break
        scene = lbl.stem
        pv, pi = dmpv.base() / "images_vis" / f"{scene}.jpg", dmpv.base() / "images_ir" / f"{scene}.jpg"
        if not pv.exists() or not pi.exists():
            continue
        vis = ImageOps.exif_transpose(Image.open(pv)).convert("RGB")
        ir = ImageOps.exif_transpose(Image.open(pi)).convert("L")
        if vis.size != ir.size:
            continue
        W, H = vis.size
        h, s, v = (np.asarray(c, dtype=np.int32) for c in vis.convert("HSV").split())
        blue = (h > 135) & (h < 185) & (s > 50) & (v > 50)          # PIL hue 0-255: blue ~ 150-175
        t = np.asarray(ir, dtype=np.int32)
        warm = t > max(110, int(np.percentile(t, 60)))
        cov = np.minimum(_coverage(blue, size, stride), _coverage(warm, size, stride))
        boxes = []
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(x) for x in p[1:5])
                boxes.append(((cx - bw / 2) * W - NORMAL_CLEARANCE_PX, (cy - bh / 2) * H - NORMAL_CLEARANCE_PX,
                              (cx + bw / 2) * W + NORMAL_CLEARANCE_PX, (cy + bh / 2) * H + NORMAL_CLEARANCE_PX))
        cands = [(int(y) * stride, int(x) * stride) for y, x in zip(*np.where(cov >= PANEL_COVERAGE))]
        rng.shuffle(cands)
        chosen: list[tuple[int, int, int, int]] = []
        for y0, x0 in cands:
            r = (x0, y0, x0 + size, y0 + size)
            if any(rects_overlap(r, b) for b in boxes) or any(rects_overlap(r, c) for c in chosen):
                continue
            chosen.append(r)
            if len(chosen) >= NORMAL_PER_SCENE:
                break
        split = dmpv.fixed_split(scene)
        for r in chosen:
            dest = OUT / split / "normal"
            dest.mkdir(parents=True, exist_ok=True)
            stem = f"dmpv_{scene}_n{made:05d}"
            vis.crop(r).save(dest / f"{stem}_rgb.jpg", quality=95)
            ir.crop(r).save(dest / f"{stem}_thermal.jpg", quality=95)
            counts[split]["normal"] += 1
            made += 1
            box = ((r[0] + r[2]) / 2 / W, (r[1] + r[3]) / 2 / H, size / W, size / H)
            rows.append({"id": stem, "class": "normal", "split": split, "source_label": NORMAL_LABEL,
                         "scene": scene, "box": " ".join(f"{x:.5f}" for x in box),
                         "rgb": f"{split}/normal/{stem}_rgb.jpg", "thermal": f"{split}/normal/{stem}_thermal.jpg"})
    return made


def main() -> None:
    _, remap = load_label_map()
    wins = dmpv.windows(map_label, remap)
    print(f"DM-PV windows: {len(wins)}")
    if OUT.exists():
        shutil.rmtree(OUT)

    rows, counts = [], defaultdict(Counter)
    cache: dict[str, tuple[Image.Image, Image.Image]] = {}
    for i, w in enumerate(sorted(wins, key=lambda w: w.scene)):
        if w.scene not in cache:
            cache.clear()  # windows are sorted by scene, so keep only the current scene in memory
            vis = ImageOps.exif_transpose(Image.open(dmpv.base() / "images_vis" / f"{w.scene}.jpg")).convert("RGB")
            ir = ImageOps.exif_transpose(Image.open(dmpv.base() / "images_ir" / f"{w.scene}.jpg")).convert("L")
            cache[w.scene] = (vis, ir)
        vis, ir = cache[w.scene]
        if vis.size != ir.size:  # boxes are shared, so both images must have the same frame size
            continue
        a = crop_window(vis, w.box, dmpv.CONTEXT_PX)
        b = crop_window(ir, w.box, dmpv.CONTEXT_PX)
        if a is None or b is None:
            continue
        split = dmpv.fixed_split(w.scene)
        dest = OUT / split / w.cls
        dest.mkdir(parents=True, exist_ok=True)
        stem = f"dmpv_{w.scene}_{i:06d}"
        a.save(dest / f"{stem}_rgb.jpg", quality=95)
        b.save(dest / f"{stem}_thermal.jpg", quality=95)
        counts[split][w.cls] += 1
        rows.append({"id": stem, "class": w.cls, "split": split, "source_label": w.source_label,
                     "scene": w.scene, "box": " ".join(f"{v:.5f}" for v in w.box),
                     "rgb": f"{split}/{w.cls}/{stem}_rgb.jpg",
                     "thermal": f"{split}/{w.cls}/{stem}_thermal.jpg"})

    n_normal = add_normal_windows(rows, counts)
    print(f"derived normal windows: {n_normal}")

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    per_class = Counter(r["class"] for r in rows)
    summary = {"pairs": len(rows), "scenes": len({r["scene"] for r in rows}),
               "per_class": dict(sorted(per_class.items())),
               "splits": {k: dict(sorted(v.items())) for k, v in counts.items()},
               "per_source_label": dict(Counter(r["source_label"] for r in rows)),
               "source": "DM-PV (ml/data/raw/local/dm_pv); dataset licence not stated"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"written {len(rows)} pairs from {summary['scenes']} scenes -> {OUT.relative_to(ROOT)}")
    for c, n in summary["per_class"].items():
        print(f"  {c:10s} {n:5d}  (train/val/test " + "/".join(str(counts[s][c]) for s in ("train", "val", "test")) + ")")


if __name__ == "__main__":
    main()
