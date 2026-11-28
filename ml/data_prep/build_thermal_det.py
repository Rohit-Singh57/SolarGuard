"""Build the THERMAL single-panel detection dataset v2 (YOLO boxes, one class "panel").

The first thermal detector (det_thermal) learnt from 250 Zenodo drone images of one site. It
boxed cell columns instead of panels on other drone photos and found nothing in close-ups.
This set adds two Roboflow sets in which EVERY panel is labelled:

    det_thermal  the existing Zenodo set (same splits)
    rf_th_panel  Roboflow yoo-hwaseung-ohjz1/panel-fyllb v2 (CC BY 4.0): drone thermal, colour
                 palettes, polygons -> boxes. The uploader's splits share 73 originals, so the
                 images are re-split by original; at most 2 augmented copies per original in train.
    rf_th_closeup Roboflow neelakshtayal-gmail-com/thermal-panel-detection v1 (CC BY 4.0):
                 close-up thermal photos of one panel. Uploader's splits kept (no shared
                 originals); one copy per original.

Every image is converted exactly like the pipeline does it (preprocess.thermal_gray, then 3
equal channels), so the detector sees training images in the same form as uploads.
Both downloads passed ml/data_prep/check_download.py and a Windows Defender scan (19 Nov 2026).

Output: ml/data/processed/det_thermal_v2/{images,labels}/{train,val,test}, data.yaml, summary.json

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_thermal_det
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter

import cv2

from ml.data_prep.build_panel_det import SPLIT_MAP, stem, to_boxes
from ml.data_prep.sources import PROCESSED, RAW, ROOT
from ml.pipeline.preprocess import gray3, load_bgr, thermal_gray

OUT = PROCESSED / "det_thermal_v2"


def write(split: str, name: str, src, boxes, counts) -> None:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), gray3(thermal_gray(load_bgr(src))),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    (OUT / "labels" / split / f"{name}.txt").write_text(
        "\n".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes))
    counts[split]["images"] += 1
    counts[split]["panels"] += len(boxes)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: Counter() for s in ("train", "val", "test")}
    per_source = Counter()

    # ---- existing Zenodo set, same splits
    old = PROCESSED / "det_thermal"
    for split in ("train", "val", "test"):
        for img in sorted((old / "images" / split).iterdir()):
            boxes = to_boxes((old / "labels" / split / f"{img.stem}.txt").read_text().splitlines(), None)
            if boxes:
                write(split, f"zenodo_{img.stem}", img, boxes, counts)
                per_source[f"zenodo_{split}"] += 1

    # ---- drone thermal: re-split by original
    base = RAW / "roboflow" / "rf_th_panel"
    groups: dict[str, list] = {}
    for s in SPLIT_MAP:
        for img in sorted((base / s / "images").iterdir()):
            boxes = to_boxes((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
            if boxes:
                groups.setdefault(stem(img), []).append((img, boxes))
    for n, (g, items) in enumerate(sorted(groups.items())):
        u = int(hashlib.md5(f"thpanel:{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "test" if u < 0.12 else "val" if u < 0.24 else "train"
        for k, (img, boxes) in enumerate(items[:2] if split == "train" else items[:1]):
            write(split, f"thpanel_{n:05d}_{k}", img, boxes, counts)
            per_source[f"thpanel_{split}"] += 1

    # ---- close-ups: uploader's splits, one copy per original
    base = RAW / "roboflow" / "rf_th_closeup"
    for s, split in SPLIT_MAP.items():
        seen: set[str] = set()
        for img in sorted((base / s / "images").iterdir()):
            if stem(img) in seen:
                continue
            seen.add(stem(img))
            boxes = to_boxes((base / s / "labels" / f"{img.stem}.txt").read_text().splitlines(), None)
            if boxes:
                write(split, f"thclose_{s}_{len(seen):05d}", img, boxes, counts)
                per_source[f"thclose_{split}"] += 1

    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: panel\n")
    summary = {"task": "detect", "class": "panel", "splits": {s: dict(c) for s, c in counts.items()},
               "per_source": dict(sorted(per_source.items())),
               "sources": ["Zenodo Thermal PV Panel Detection Dataset for UAV Inspection (det_thermal)",
                           "Roboflow yoo-hwaseung-ohjz1/panel-fyllb v2, CC BY 4.0",
                           "Roboflow neelakshtayal-gmail-com/thermal-panel-detection v1, CC BY 4.0"],
               "conversion": "preprocess.thermal_gray -> 3 equal channels (as in the pipeline)"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
