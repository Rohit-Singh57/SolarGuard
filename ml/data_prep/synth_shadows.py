"""Synthetic shadows for the RGB "shading" class.

Public RGB data only has *snow* as shading. To teach the model that shadows from poles,
buildings, trees and neighbouring panel rows also count as shading, we darken clean
"normal" training panels with three shadow types:

  hard   - one straight-edged polygon (pole, wall, roof edge)
  foliage- many soft blobs (dappled tree shade)
  band   - a slanted strip along one side (row-to-row shading in the morning/evening)

Shadows are slightly blue-tinted (lit by sky, not sun) and edge-blurred (penumbra).
Only TRAIN images are used as input and only TRAIN receives the output, so validation and
test sets stay 100% real photographs.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _mask_hard(w: int, h: int, rng: random.Random) -> Image.Image:
    m = Image.new("L", (w, h), 0)
    side = rng.choice(["left", "right", "top", "bottom"])
    a, b = rng.uniform(0.15, 0.6), rng.uniform(0.15, 0.6)
    pts = {
        "left": [(0, 0), (a * w, 0), (b * w, h), (0, h)],
        "right": [(w, 0), (w - a * w, 0), (w - b * w, h), (w, h)],
        "top": [(0, 0), (w, 0), (w, b * h), (0, a * h)],
        "bottom": [(0, h), (w, h), (w, h - b * h), (0, h - a * h)],
    }[side]
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m.filter(ImageFilter.GaussianBlur(rng.uniform(1, 0.02 * max(w, h) + 1)))


def _mask_foliage(w: int, h: int, rng: random.Random) -> Image.Image:
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    spread = rng.uniform(0.3, 0.7) * max(w, h)
    for _ in range(rng.randint(25, 60)):
        x, y = rng.gauss(cx, spread / 2), rng.gauss(cy, spread / 2)
        r = rng.uniform(0.05, 0.15) * max(w, h)
        d.ellipse([x - r, y - r * rng.uniform(0.5, 1), x + r, y + r * rng.uniform(0.5, 1)], fill=255)
    return m.filter(ImageFilter.GaussianBlur(rng.uniform(0.01, 0.03) * max(w, h)))


def _mask_band(w: int, h: int, rng: random.Random) -> Image.Image:
    m = Image.new("L", (w, h), 0)
    t0, t1 = rng.uniform(0.1, 0.4), rng.uniform(0.1, 0.4)
    if rng.random() < 0.5:  # bottom band
        pts = [(0, h), (w, h), (w, h - t1 * h), (0, h - t0 * h)]
    else:  # side band
        pts = [(0, 0), (t0 * w, 0), (t1 * w, h), (0, h)]
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m.filter(ImageFilter.GaussianBlur(rng.uniform(1, 4)))


MASKS = {"hard": _mask_hard, "foliage": _mask_foliage, "band": _mask_band}


def add_shadow(im: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    im = im.convert("RGB")
    w, h = im.size
    kind = rng.choice(list(MASKS))
    for _ in range(10):  # require a visible shadow: 10-70% of the image covered
        mask = np.asarray(MASKS[kind](w, h, rng), dtype=np.float32) / 255.0
        if 0.10 <= mask.mean() <= 0.70:
            break
    strength = rng.uniform(0.45, 0.75)  # fraction of light removed in full shadow
    tint = np.array([1.0, 1.0, rng.uniform(1.03, 1.12)], dtype=np.float32)  # bluish sky light
    arr = np.asarray(im, dtype=np.float32)
    shade = (1 - strength * mask)[..., None] * np.where(mask[..., None] > 0.05, tint, 1.0)
    out = np.clip(arr * shade, 0, 255).astype(np.uint8)
    return Image.fromarray(out), kind


def generate(normal_train_images: list[Path], n: int, seed: int = 42):
    """Yield (source_path, shadowed_image, shadow_kind) for n images."""
    rng = random.Random(seed)
    if not normal_train_images:
        return
    pool = list(normal_train_images)
    rng.shuffle(pool)
    for i in range(n):
        src = pool[i % len(pool)]
        try:
            img, kind = add_shadow(Image.open(src), rng)
        except Exception:
            continue
        yield src, img, kind
