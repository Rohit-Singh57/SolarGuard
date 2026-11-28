"""Thermal factor for severity (blueprint Section 8.2 / 11).

The blueprint defines delta-T = T_max(hottest cell) - T_median(panel) in degrees C. Uploaded
thermal JPEGs carry no radiometric temperatures, so a PROXY is used instead:

    contrast = mean intensity of the hottest cell - median intensity of the panel   (gray levels)
    thermal factor T = min(contrast / thermal_contrast_max, 1)

This is relative within one image (camera auto-scaling changes it between images) and is NOT a
temperature. ``delta_t`` is therefore reported as None; the proxy is ``thermal_contrast``.
"""
from __future__ import annotations

import cv2
import numpy as np

from ml.pipeline.cell_splitter import cell_grid


def thermal_contrast(panel_gray: np.ndarray, grid: tuple[int, int]) -> float:
    rows, cols = cell_grid(panel_gray.shape[1], panel_gray.shape[0], grid)
    cells = cv2.resize(panel_gray.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    return float(max(cells.max() - np.median(panel_gray), 0.0))


def thermal_factor(contrast: float, contrast_max: float) -> float:
    return float(min(contrast / contrast_max, 1.0))
