"""Build "outlier" images: crops that show NO solar panel (ground, roofs, vegetation, roads).

Used for outlier-exposure training (the classifier is pushed towards "no confident class" on
them) and as a second, easier UNKNOWN test (non-panel input). They are cut from the panel
detection datasets, from regions that do not touch any labelled panel box.

These are deliberately a different kind of image from the held-out UNKNOWN labels
(classes.yaml -> unknown_holdout), which stay untouched for evaluation.

Output:
    ml/data/processed/outliers/<modality>/<split>/background/*.jpg   (thermal = grayscale)

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_outlier_sets
"""
from __future__ import annotations

import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from ml.data_prep.build_cls_datasets import rects_overlap, rf_stem, yolo_line_to_box
from ml.data_prep.sources import LOCAL, PROCESSED, RAW, ROOT

OUT = PROCESSED / "outliers"
SOURCES = {  # modality -> (dataset folder, crops per image, max images)
    "thermal": (LOCAL["zenodo_thermal_detection"], 10, 10_000),
    "rgb": (RAW / "roboflow" / "rf_foia_panels", 2, 2_000),
}
MIN_SIDE, MAX_SIDE, TRIES, SEED = 48, 192, 400, 42


def split_of(key: str) -> str:
    """Stable 70/15/15 split by original image, so crops of one photo stay together."""
    u = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u <= 0.70 else ("val" if u <= 0.85 else "test")


def main() -> None:
    rng = random.Random(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    counts: Counter = Counter()
    for modality, (base, per_image, max_images) in SOURCES.items():
        by_stem: dict[str, Path] = {}
        for lbl in sorted(base.rglob("labels/*.txt")):
            by_stem.setdefault(rf_stem(lbl), lbl)  # one copy per original (Roboflow augmentations)
        labels = list(by_stem.values())
        rng.shuffle(labels)
        saved = defaultdict(int)
        for lbl in labels[:max_images]:
            img = next((lbl.parent.parent / "images" / (lbl.stem + e) for e in (".jpg", ".jpeg", ".png")
                        if (lbl.parent.parent / "images" / (lbl.stem + e)).exists()), None)
            if img is None:
                continue
            try:
                im = ImageOps.exif_transpose(Image.open(img)).convert("L" if modality == "thermal" else "RGB")
            except Exception:
                continue
            W, H = im.size
            panels = []
            for line in lbl.read_text().splitlines():
                box = yolo_line_to_box(line.split()) if len(line.split()) >= 5 else None
                if box:
                    cx, cy, w, h = box
                    panels.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
            split, done = split_of(f"{modality}:{rf_stem(img)}"), []
            for _ in range(TRIES):
                if len(done) >= per_image:
                    break
                side = rng.randint(MIN_SIDE, min(MAX_SIDE, W, H))
                x0, y0 = rng.randint(0, W - side), rng.randint(0, H - side)
                r = (x0, y0, x0 + side, y0 + side)
                if any(rects_overlap(r, p) for p in panels) or any(rects_overlap(r, d) for d in done):
                    continue
                done.append(r)
            for r in done:
                d = OUT / modality / split / "background"
                d.mkdir(parents=True, exist_ok=True)
                im.crop(r).save(d / f"{modality}_{saved[split]:05d}.jpg", quality=95)
                saved[split] += 1
                counts[(modality, split)] += 1
    for (m, s), n in sorted(counts.items()):
        print(f"  {m:8s} {s:6s} {n}")
    print(f"written -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
