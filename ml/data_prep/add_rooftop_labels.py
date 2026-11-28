"""Add the hand-corrected rooftop photos to the tilted-box training set (det_panel_obb).

Input: the corrected labels exported from the labelling tool as YOLOv8 / Ultralytics
SEGMENTATION, unzipped anywhere under
    ml/data/raw/own_rooftop/labelled/
(any folder layout: every label .txt is matched to the image with the same name; Roboflow's
renamed files "roof_0001_..._jpg.rf.<hash>" are recognised by their roof_NNNN prefix).

What it does
    - each panel polygon -> its minimum-area rotated rectangle (same as every other source);
      lines that are plain upright boxes (no polygon) are skipped and counted;
    - split by PHOTO (roof_NNNN, never by file, so augmented copies stay together) with a fixed
      hash: 30% test, 15% val, 55% train. The test photos are never trained on, so
      compare_panel_detectors reports a separate "rooftop" score: does the retrained detector
      outline THIS kind of photo better?
    - train photos are written 3 times (they are few next to ~1,900 other training images);
    - files are named rooftop_*; any earlier rooftop_* files are replaced, so it can be re-run
      after more photos are labelled;
    - train_angled.txt / val_angled.txt (the lists data_angled.yaml trains on) are rebuilt:
      every train / val image except solarseg (upright labels, see build_panel_obb.py).

Run from the project root, then retrain and compare:
    .venv\\Scripts\\python -m ml.data_prep.add_rooftop_labels
    .venv\\Scripts\\python -m ml.training.train_detector --modality panel_obb
    .venv\\Scripts\\python -m ml.training.compare_panel_detectors
Guide: docs/Labelling_Guide.md
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from ml.data_prep.build_panel_obb import OUT, polygons, rect_of, write
from ml.data_prep.sources import RAW

LABELLED = RAW / "own_rooftop" / "labelled"
IMG_EXT = {".jpg", ".jpeg", ".png"}
TRAIN_COPIES = 3


def split_of(photo: str) -> str:
    u = int(hashlib.md5(f"rooftop:{photo}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < 0.30 else "val" if u < 0.45 else "train"


def main() -> None:
    labels = sorted(LABELLED.rglob("*.txt"))
    if not labels:
        print(f"No labels found under {LABELLED}. Export the corrected project as YOLOv8 segmentation there.")
        return
    images = {p.stem: p for p in LABELLED.rglob("*") if p.suffix.lower() in IMG_EXT}
    # remove the previous rooftop files
    for d in ("images", "labels"):
        for f in (OUT / d).rglob("rooftop_*"):
            f.unlink()
    counts = {s: Counter() for s in ("train", "val", "test")}
    stats, per_photo = Counter(), defaultdict(int)
    for lab in labels:
        img = images.get(lab.stem)
        if img is None:
            stats["label_without_image"] += 1
            continue
        m = re.match(r"(roof_\d{4})", lab.stem)
        photo = m.group(1) if m else lab.stem
        polys, had_box = polygons(lab.read_text().splitlines(), None)
        stats["upright_box_lines_skipped"] += int(had_box)
        polys = [q for q in polys if len(q) >= 4]
        if not polys:
            stats["no_polygons"] += 1
            continue
        W, H = Image.open(img).size
        rects = [r for r in (rect_of(p * [W, H]) for p in polys) if r is not None]
        split = split_of(photo)
        per_photo[photo] += 1
        for k in range(TRAIN_COPIES if split == "train" else 1):
            write(split, f"rooftop_{photo}_{per_photo[photo]}_{k}", img, rects, (W, H), counts)
        stats[f"photos_{split}"] += 1
        stats["panels"] += len(rects)

    for s in ("train", "val"):
        files = sorted(f for f in (OUT / "images" / s).iterdir() if not f.name.startswith("solarseg_"))
        (OUT / f"{s}_angled.txt").write_text("\n".join(f.as_posix() for f in files) + "\n")
        stats[f"{s}_angled_images"] = len(files)
    summary = json.loads((OUT / "summary.json").read_text())
    summary["rooftop_own"] = {"source": "own rooftop photos, outlines corrected by hand (docs/Labelling_Guide.md)",
                              "split": "by photo: 30% test / 15% val / 55% train (train written 3x)", **dict(stats)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
