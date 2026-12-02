"""Fit the "solar scene" gate: does an uploaded image show solar panels at all?

The panel detector finds box-shaped things in almost any picture (people, buildings, abstract
art), so a whole-image check runs before detection. It is a one-class check, the same idea as
the panel-level UNKNOWN check:

    feature  = ImageNet EfficientNet-B0 global feature of the whole image (1280-d, L2-normalised)
    score    = mean cosine distance to the k nearest TRAIN images of real solar scenes
    reject   if score > threshold

The threshold keeps ``--keep`` (default 99%) of the VALIDATION solar images, so it is set from
solar images only. Non-solar images are used only to report how many are rejected.

Positives (whole images, per modality) come from the detection datasets:
    rgb      det_panel, det_panel_obb, det_rgb       (drone, rooftop, ground, close-up)
    thermal  det_thermal, det_thermal_v2, det_thermal_obb
Negatives for the report: scikit-image sample photos, Windows wallpapers, and any extra folder
given with --negatives (e.g. images that should be rejected).

Output: ml/weights/scene_gate/scene_gate.pt (feature banks + thresholds), scene_gate_metrics.json

Run from the project root:
    .venv\\Scripts\\python -m ml.training.fit_scene_gate
"""
from __future__ import annotations

import argparse
import json
import zlib
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")       # the ImageNet weights are already cached

import numpy as np
import torch

import cv2

from ml.pipeline.preprocess import load_bgr, thermal_gray
from ml.pipeline.scene_gate import SceneGate, embed_paths, prepare

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml" / "data" / "processed"
OUT = ROOT / "ml" / "weights" / "scene_gate"
SETS = {"rgb": ["det_panel", "det_panel_obb", "det_rgb"],
        "thermal": ["det_thermal", "det_thermal_v2", "det_thermal_obb"]}
# Panel crops (close-ups of single panels) widen the bank; used for the bank only.
CROPS = {"rgb": ["rgb_cls", "panel_cls"], "thermal": ["thermal_cls", "thermal_panel_cls", "thermal_extra_cls"]}
# Thermal datasets are grayscale; uploads are often colour palettes (ironbow, rainbow...).
# A palette image reaches the pipeline as thermal_gray(palette), so the bank gets those too.
PALETTES = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_HOT, cv2.COLORMAP_JET, cv2.COLORMAP_PLASMA,
            cv2.COLORMAP_MAGMA, cv2.COLORMAP_RAINBOW, cv2.COLORMAP_TURBO]
EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def solar_images(modality: str, split: str) -> list[Path]:
    seen, out = set(), []
    for name in SETS[modality]:
        folder = DATA / name / "images" / split
        for p in sorted(folder.glob("*")) if folder.exists() else []:
            if p.suffix.lower() in EXT and p.name not in seen:
                seen.add(p.name)
                out.append(p)
    return out


def crop_images(modality: str, n: int, rng) -> list[Path]:
    paths = [p for name in CROPS[modality] for p in (DATA / name / "train").rglob("*")
             if p.suffix.lower() in EXT]
    fus = [p for p in (DATA / "fusion_cls" / "train").rglob(f"*_{modality}.*") if p.suffix.lower() in EXT]
    paths += fus
    return [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]


def palette_loader(path: Path) -> np.ndarray:
    """Grayscale thermal file -> random colour palette -> what the pipeline sees (intensity)."""
    gray = thermal_gray(load_bgr(path))
    cmap = PALETTES[zlib.crc32(path.name.encode()) % len(PALETTES)]
    return prepare(thermal_gray(cv2.applyColorMap(gray, cmap)))


def negative_images(extra: list[str], tmp: Path) -> list[Path]:
    """scikit-image sample photos (bundled, no download), Windows wallpapers, extra folders."""
    import skimage.data as sd
    from PIL import Image
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for name in ["astronaut", "camera", "coffee", "chelsea", "rocket", "coins", "moon", "page", "text",
                 "horse", "clock", "brick", "grass", "gravel", "hubble_deep_field", "immunohistochemistry",
                 "logo", "colorwheel", "motorcycle_left"]:
        try:
            img = getattr(sd, name)() if name != "motorcycle_left" else sd.stereo_motorcycle()[0]
        except Exception:
            continue
        img = np.asarray(img).astype(np.float32) if np.asarray(img).dtype == bool else np.asarray(img)
        if img.dtype != np.uint8:
            img = (255 * (img.astype(np.float32) - img.min()) / max(float(img.max() - img.min()), 1e-6)).astype(np.uint8)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[..., :3]
        p = tmp / f"skimage_{name}.png"
        Image.fromarray(img).save(p)
        out.append(p)
    for folder in [Path(r"C:\Windows\Web\Wallpaper"), Path(r"C:\Windows\Web\4K\Wallpaper"), *map(Path, extra)]:
        if folder.exists():
            out += [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in EXT]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=float, default=0.99, help="share of validation solar images to accept")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--negatives", nargs="*", default=[], help="extra folders of non-solar images")
    ap.add_argument("--max-train", type=int, default=6000, help="cap of whole solar images in the bank per modality")
    ap.add_argument("--crops", type=int, default=2000, help="panel crops added to the bank per modality")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    banks, thresholds, metrics = {}, {}, {"keep_target": args.keep, "k": args.k}

    negs = negative_images(args.negatives, OUT / "_negatives")
    neg_by_mod = {}
    for m in ("rgb", "thermal"):
        train = solar_images(m, "train")
        if len(train) > args.max_train:
            train = [train[i] for i in sorted(rng.choice(len(train), args.max_train, replace=False))]
        val, test = solar_images(m, "val"), solar_images(m, "test")
        print(f"{m}: train {len(train)}  val {len(val)}  test {len(test)}  negatives {len(negs)}")
        train = train + crop_images(m, args.crops, rng)
        feats = {s: embed_paths(paths, m, device)
                 for s, paths in (("train", train), ("val", val), ("test", test), ("neg", negs))}
        if m == "thermal":            # palette versions of the solar images, in bank and val/test
            for s, paths in (("train", train), ("val", val), ("test", test)):
                feats[s] = np.concatenate([feats[s], embed_paths(paths, m, device, loader=palette_loader)])
        gate = SceneGate({m: feats["train"]}, {m: 0.0}, args.k)
        sc = {s: gate.score(feats[s], m) for s in ("val", "test", "neg")}
        thr = float(np.quantile(sc["val"], args.keep))
        banks[m], thresholds[m] = feats["train"], thr
        neg_by_mod[m] = sc["neg"]
        metrics[m] = {
            "n_bank": len(feats["train"]), "threshold": round(thr, 4),
            "val_accepted_pct": round(100 * float((sc["val"] <= thr).mean()), 2),
            "test_accepted_pct": round(100 * float((sc["test"] <= thr).mean()), 2),
            "negatives_rejected_pct": round(100 * float((sc["neg"] > thr).mean()), 2),
            "score_quantiles_val": [round(float(q), 4) for q in np.quantile(sc["val"], [0.5, 0.9, 0.99, 1.0])],
            "score_quantiles_neg": [round(float(q), 4) for q in np.quantile(sc["neg"], [0.0, 0.1, 0.5])],
        }
        print(json.dumps(metrics[m], indent=1))
    metrics["negatives"] = {p.name: {m: round(float(neg_by_mod[m][i]), 4) for m in neg_by_mod}
                            for i, p in enumerate(negs)}
    SceneGate(banks, thresholds, args.k).save(OUT / "scene_gate.pt")
    (OUT / "scene_gate_metrics.json").write_text(json.dumps(metrics, indent=1))
    print("saved", (OUT / "scene_gate.pt").relative_to(ROOT))


if __name__ == "__main__":
    main()
