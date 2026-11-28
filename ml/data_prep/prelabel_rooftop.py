"""Draft panel outlines for NEW rooftop photos, to be corrected by hand in a labelling tool.

Close, steep rooftop photos (grey half-cut panels filling the frame) are missing from the
public datasets, so the tilted detector (det_panel_obb) cannot outline their panels
(docs/Data_Pipeline.md 16). They are labelled by hand; this script gives a head start: it runs
the app's own panel finding on every photo and writes a four-corner draft outline per panel.
Correcting a draft is much faster than drawing every panel from scratch.

Put the photos (JPG / PNG, your own or used with permission) in
    ml/data/raw/own_rooftop/photos/
then run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.prelabel_rooftop

Output in ml/data/raw/own_rooftop/drafts/:
    images/       the photos re-saved upright (phone EXIF rotation applied) as JPG; UPLOAD THESE,
                  not the originals, so the drafts line up with the image in every tool
    labels/       one YOLO segmentation file per photo: "0 x1 y1 x2 y2 x3 y3 x4 y4" (normalised)
    data.yaml     so the folder imports as an Ultralytics / YOLOv8 segmentation dataset
    coco.json     the same drafts as COCO instance segmentation (for tools that prefer COCO)
    preview/      every photo with its drafts drawn, and contact_sheet.jpg

Guide: docs/Labelling_Guide.md. After correcting, export as YOLOv8 segmentation into
ml/data/raw/own_rooftop/labelled/ and run ml.data_prep.add_rooftop_labels.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from ml.data_prep.sources import RAW
from ml.pipeline.preprocess import load_bgr, load_config
from ml.pipeline.run_pipeline import _locate

BASE = RAW / "own_rooftop"
PHOTOS, DRAFTS = BASE / "photos", BASE / "drafts"
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def drafts_for(bgr: np.ndarray, cfg: dict) -> list[np.ndarray]:
    """Four-corner draft per panel: the app's own result (outlines / tilted boxes / upright
    boxes, whichever it trusts for this photo)."""
    return [np.asarray(p["quad"], np.float32) for p in _locate("rgb", bgr, None, cfg) if not p["whole_image"]]


def main() -> None:
    photos = sorted(p for p in PHOTOS.glob("*") if p.suffix.lower() in EXT)
    if not photos:
        PHOTOS.mkdir(parents=True, exist_ok=True)
        print(f"No photos yet. Put them in {PHOTOS} and run again.")
        return
    if DRAFTS.exists():
        shutil.rmtree(DRAFTS)
    for d in ("images", "labels", "preview"):
        (DRAFTS / d).mkdir(parents=True)
    cfg = load_config()
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "panel"}]}
    tiles, total = [], 0
    for n, src in enumerate(photos, 1):
        bgr = load_bgr(src)                                 # EXIF rotation applied
        H, W = bgr.shape[:2]
        name = f"roof_{n:04d}_{src.stem[:40].replace(' ', '_')}"
        cv2.imwrite(str(DRAFTS / "images" / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        quads = [q.clip([0, 0], [W - 1, H - 1]).astype(np.float32) for q in drafts_for(bgr, cfg)]
        (DRAFTS / "labels" / f"{name}.txt").write_text(
            "\n".join("0 " + " ".join(f"{v:.6f}" for v in (q / [W, H]).flatten()) for q in quads))
        coco["images"].append({"id": n, "file_name": f"{name}.jpg", "width": W, "height": H})
        for q in quads:
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": n, "category_id": 1,
                                        "segmentation": [q.flatten().round(1).tolist()],
                                        "bbox": [round(float(x0), 1), round(float(y0), 1), round(float(x1 - x0), 1), round(float(y1 - y0), 1)],
                                        "area": round(float(cv2.contourArea(q)), 1), "iscrowd": 0})
        vis = bgr.copy()
        for q in quads:
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 255, 0), max(2, round(max(H, W) / 400)))
        cv2.imwrite(str(DRAFTS / "preview" / f"{name}.jpg"), vis)
        s = 300 / max(H, W)
        t = cv2.resize(vis, (int(W * s), int(H * s)))
        tiles.append(cv2.copyMakeBorder(t, 0, 300 - t.shape[0], 0, 300 - t.shape[1], cv2.BORDER_CONSTANT))
        total += len(quads)
        print(f"{name}: {len(quads)} draft outlines")
    (DRAFTS / "coco.json").write_text(json.dumps(coco))
    (DRAFTS / "data.yaml").write_text("path: .\ntrain: images\nval: images\nnames:\n  0: panel\n")
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    cv2.imwrite(str(DRAFTS / "preview" / "contact_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print(f"{len(photos)} photos, {total} draft outlines -> {DRAFTS}")


if __name__ == "__main__":
    main()
