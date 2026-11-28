"""Stage 2 - loading and pre-processing, plus the shared pipeline config.

- Images are loaded with EXIF orientation applied.
- Thermal images are reduced to ONE intensity channel (palette or grayscale -> gray). The
  thermal classifier, the fusion thermal branch and the thermal detector were all trained
  on grayscale images.
- Resizing / letterboxing to the detector size is done by the detector itself.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "ml" / "weights"


@lru_cache(maxsize=1)
def load_config() -> dict:
    return yaml.safe_load((ROOT / "ml" / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))


def load_bgr(path: str | Path) -> np.ndarray:
    """Image file -> BGR uint8 array (OpenCV order), EXIF rotation applied."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def thermal_gray(bgr: np.ndarray) -> np.ndarray:
    """Thermal image (grayscale or colour palette) -> single-channel intensity (uint8)."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def gray3(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
