"""Stage 1 - image validation: format, size, corruption, resolution, blur, modality.

Every check returns {"name", "ok", "message"}; the first failed check rejects the image.
The "solar content" check is done after loading by the whole-image scene gate
(scene_gate.py, "does not appear to show solar panels") and then by the panel detector (no
detection -> "No solar panels found in this image"); the fusion-pair check is ``validate_pair``.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ml.pipeline.preprocess import load_bgr

MSG = {
    "format": "Unsupported format. Use JPG, PNG or TIFF.",
    "size": "File too large.",
    "corrupt": "File is corrupted.",
    "resolution": "Image resolution too low.",
    "blur": "Image is too blurry.",
}


def palette_score(bgr: np.ndarray) -> float:
    """How far colour is from being a function of brightness: 0 = fully set by brightness (a
    thermal colour palette maps one temperature to one colour), about 0.5-1 = a real photo,
    where the same brightness appears in many colours. Share of the a*b* colour variance left
    inside 32 lightness bins (CIELAB)."""
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    bins = np.clip((lab[:, 0] / 100 * 32).astype(int), 0, 31)
    ab, total = lab[:, 1:], lab[:, 1:].var(0).sum() + 1e-6
    within = sum((bins == b).sum() * ab[bins == b].var(0).sum() for b in np.unique(bins))
    return float(within / len(lab) / total)


def looks_like(bgr: np.ndarray, cfg: dict) -> str:
    """'thermal' if the image is grayscale or a colour palette, else 'rgb'.

    Palette = very saturated AND colour set by brightness. Saturation alone also flagged vivid
    outdoor photos (deep blue panels, blue sky, autumn leaves) as thermal."""
    s = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    channel_diff = np.abs(s.astype(np.float32) - s.mean(2, keepdims=True)).mean()
    if channel_diff <= cfg["gray_channel_diff_max"]:
        return "thermal"
    saturation = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1].mean()
    palette = saturation >= cfg["palette_saturation_min"] and palette_score(s) < cfg["palette_score_max"]
    return "thermal" if palette else "rgb"


def sharpness(bgr: np.ndarray) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if max(g.shape) > 1024:                                   # same scale for every image
        f = 1024 / max(g.shape)
        g = cv2.resize(g, (int(g.shape[1] * f), int(g.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def validate_image(path: str | Path, modality: str, cfg: dict) -> dict:
    """modality: 'rgb' or 'thermal' (what the user says this file is)."""
    path, checks = Path(path), []

    def add(name: str, ok: bool, message: str = "") -> bool:
        checks.append({"name": name, "ok": bool(ok), "message": "" if ok else message})
        return bool(ok)

    def result(extra: dict | None = None) -> dict:
        bad = next((c for c in checks if not c["ok"]), None)
        return {"ok": bad is None, "message": bad["message"] if bad else "", "modality": modality,
                "file": path.name, "checks": checks, **(extra or {})}

    try:
        with Image.open(path) as im:
            fmt = im.format
            im.verify()
    except Exception:
        fmt = None
    known_ext = path.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    if not add("format", fmt in cfg["allowed_formats"], MSG["corrupt"] if fmt is None and known_ext else MSG["format"]):
        return result()
    if not add("size", path.stat().st_size <= cfg["max_size_mb"] * 1024 * 1024, MSG["size"]):
        return result()
    try:
        bgr = load_bgr(path)
    except Exception:
        add("corrupt", False, MSG["corrupt"])
        return result()
    add("corrupt", True)
    h, w = bgr.shape[:2]
    info = {"width": w, "height": h}
    if not add("resolution", max(w, h) >= cfg["min_width"] and min(w, h) >= cfg["min_height"], MSG["resolution"]):
        return result(info)
    seen = looks_like(bgr, cfg)
    info["looks_like"] = seen
    if not add("modality", seen == modality,
               f"This looks like {'an RGB' if seen == 'rgb' else 'a thermal'} image, but "
               f"{'Thermal' if modality == 'thermal' else 'RGB'} was selected."):
        return result(info)
    sharp = sharpness(bgr)
    info["sharpness"] = round(sharp, 1)
    limit = cfg["blur_laplacian_threshold_thermal" if modality == "thermal" else "blur_laplacian_threshold"]
    add("blur", sharp >= limit, MSG["blur"])
    return result(info)


def validate_pair(rgb: dict, thermal: dict, cfg: dict) -> dict:
    """Fusion: both images must show the same frame (compatible aspect ratio)."""
    a, b = rgb["width"] / rgb["height"], thermal["width"] / thermal["height"]
    ok = abs(a - b) / a <= cfg["pair_aspect_tolerance"]
    return {"name": "pair", "ok": ok,
            "message": "" if ok else "RGB and thermal images do not appear to be a pair."}
