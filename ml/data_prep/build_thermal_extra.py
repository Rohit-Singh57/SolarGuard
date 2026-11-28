"""Extra THERMAL classifier crops in a new camera / palette style (normal + synthetic hotspot).

Why: the thermal classifier's "normal" examples are mostly tiny blurry module crops
(infrared_solar_modules) and DM-PV panels; its hotspot examples come from sharper cameras. On
other drone thermal photos it called almost every panel "hotspot" (then reported UNKNOWN).

Source: the panels of the Roboflow drone thermal set (rf_th_panel, CC BY 4.0) as boxed in
det_thermal_v2 (same train / val / test split by original image as the detector). The set has
panel boxes but no condition labels, so:

    normal    PSEUDO-LABEL. Panels with no hot area: heat score z < Z_MAX AND spot score
              < SPOT_MAX (both measured on the panel, see below). Most panels in an inspection
              are healthy and these thresholds keep the most uniform ~35%; checked by eye on
              a sample sheet (docs/figures/thermal_extra_samples.jpg).
    hotspot   SYNTHETIC. Other uniform panels with 1-2 painted hot spots (Gaussian blobs,
              cell-sized, +25..70 gray levels). Without them the new style would only ever
              be "normal" and the model could learn "this camera = normal".

Crops are cut exactly like the pipeline does (run_pipeline._crop, square, 10% margin) from the
gray (thermal_gray) image. Uploads of the user's own inspections are checked against the source
images (perceptual hash) so none of them is used for training.

Output: ml/data/processed/thermal_extra_cls/{train,val,test}/{normal,hotspot}/*.jpg + summary.json

Run from the project root:
    .venv\\Scripts\\python -m ml.data_prep.build_thermal_extra
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from ml.data_prep.sources import PROCESSED, ROOT
from ml.pipeline.run_pipeline import _crop

SRC = PROCESSED / "det_thermal_v2"
OUT = PROCESSED / "thermal_extra_cls"
Z_MAX, SPOT_MAX = 1.2, 1.2
CAP = {"train": (6000, 2000), "val": (800, 300), "test": (800, 300)}     # (normal, synthetic hotspot)
SIZE = 224


def heat_z(panel: np.ndarray) -> float:
    """(hottest 0.5% of the smoothed panel - median) / IQR: a large, clearly hotter area."""
    g = cv2.GaussianBlur(panel.astype(np.float32), (0, 0), max(min(panel.shape) / 40, 1))
    return float((np.percentile(g, 99.5) - np.median(g)) / (np.subtract(*np.percentile(g, [75, 25])) + 2))


def spot(panel: np.ndarray) -> float:
    """Small bright spot: white top-hat peak / IQR."""
    k = max(int(min(panel.shape) / 6) | 1, 3)
    th = cv2.morphologyEx(cv2.GaussianBlur(panel.astype(np.float32), (3, 3), 0), cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return float(np.percentile(th, 99.7) / (np.subtract(*np.percentile(panel, [75, 25])) + 2))


def paint_hotspot(crop: np.ndarray, inner: tuple, rng: random.Random) -> np.ndarray:
    x0, y0, x1, y1 = inner
    out = crop.astype(np.float32)
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    for _ in range(rng.choice((1, 1, 2))):
        cx, cy = rng.uniform(x0 + 0.15 * (x1 - x0), x1 - 0.15 * (x1 - x0)), rng.uniform(y0 + 0.15 * (y1 - y0), y1 - 0.15 * (y1 - y0))
        r = rng.uniform(0.04, 0.12) * min(x1 - x0, y1 - y0)
        out += rng.uniform(25, 70) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    return out.clip(0, 255).astype(np.uint8)


def ahash(gray: np.ndarray) -> np.ndarray:
    s = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    return (s > s.mean()).flatten()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    rng = random.Random(0)
    uploads = [ahash(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
               for p in (ROOT / "backend" / "storage" / "inspections").glob("*/input/thermal.jpg")]
    summary = {"z_max": Z_MAX, "spot_max": SPOT_MAX, "splits": {}, "uploads_matched": []}
    for split in ("train", "val", "test"):
        uniform = []
        for img in sorted((SRC / "images" / split).glob("thpanel_*.jpg")):
            g = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            h = ahash(g)
            if any((h != u).mean() < 0.06 for u in uploads):          # an upload of the user: never train on it
                summary["uploads_matched"].append(img.name)
                continue
            H, W = g.shape
            for k, line in enumerate((SRC / "labels" / split / f"{img.stem}.txt").read_text().splitlines()):
                cx, cy, w, hh = map(float, line.split()[1:])
                if w * W < 24 or hh * H < 24 or cx - w / 2 < 0.01 or cx + w / 2 > 0.99 or cy - hh / 2 < 0.01 or cy + hh / 2 > 0.99:
                    continue                                          # tiny or cut by the image border
                q = (np.array([[cx - w / 2, cy - hh / 2], [cx + w / 2, cy - hh / 2], [cx + w / 2, cy + hh / 2],
                               [cx - w / 2, cy + hh / 2]]) * [W, H]).astype(np.float32)
                crop, (x0, y0, x1, y1) = _crop(g, q, 0.10)
                panel = crop[y0:y1, x0:x1]
                m = int(min(panel.shape) * 0.08)
                panel = panel[m:panel.shape[0] - m, m:panel.shape[1] - m]
                if panel.size >= 400 and heat_z(panel) < Z_MAX and spot(panel) < SPOT_MAX:
                    uniform.append((img.stem, k, crop, (x0, y0, x1, y1)))
        rng.shuffle(uniform)
        n_norm, n_hot = CAP[split]
        n_norm = min(n_norm, int(len(uniform) * 0.75))
        n_hot = min(n_hot, len(uniform) - n_norm)
        for c in ("normal", "hotspot"):
            (OUT / split / c).mkdir(parents=True, exist_ok=True)
        for stem, k, crop, _ in uniform[:n_norm]:
            cv2.imwrite(str(OUT / split / "normal" / f"{stem}_{k}.jpg"), cv2.resize(crop, (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 95])
        for stem, k, crop, inner in uniform[n_norm:n_norm + n_hot]:
            hot = paint_hotspot(crop, inner, rng)
            cv2.imwrite(str(OUT / split / "hotspot" / f"{stem}_{k}_synth.jpg"), cv2.resize(hot, (SIZE, SIZE)), [cv2.IMWRITE_JPEG_QUALITY, 95])
        summary["splits"][split] = {"uniform_panels": len(uniform), "normal": n_norm, "hotspot_synthetic": n_hot}
        print(split, summary["splits"][split], flush=True)
    summary["source"] = "det_thermal_v2 thpanel_* (Roboflow yoo-hwaseung-ohjz1/panel-fyllb v2, CC BY 4.0)"
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
