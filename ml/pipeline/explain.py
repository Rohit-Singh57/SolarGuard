"""Stage 8 - Grad-CAM overlay and per-cell attribution.

The maps are produced with the prediction (classifiers.py): the 7 x 7 Grad-CAM ("cams") and a
sharper map gated by it ("cams_fine", shown to the user: LayerCAM of blocks 3 and 4,
averaged with the map of the mirrored crop). Here a map is
- resized to the panel crop and blended on it (jet colour map, stronger where the map is higher);
- averaged over each cell of the grid: cells with mean activation above the threshold are the
  "affected cells", and their share of all cells is the affected area used for severity.
"""
from __future__ import annotations

import cv2
import numpy as np

from ml.pipeline.cell_splitter import cell_grid, cell_name


def overlay(crop: np.ndarray, cam: np.ndarray, opacity: float = 0.6, floor: float = 0.1) -> np.ndarray:
    """crop: BGR or gray; cam: 2-D map in 0..1 (any size). Returns a BGR image.
    The colour is blended in proportion to the map (none below ``floor``), so the panel stays
    visible and only the regions the model used are coloured."""
    base = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop
    heat = np.clip(cv2.resize(cam.astype(np.float32), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1)
    colour = cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_JET).astype(np.float32)
    a = (opacity * np.clip((heat - floor) / (1 - floor), 0, 1) ** 0.7)[..., None]
    return np.uint8(base.astype(np.float32) * (1 - a) + colour * a)


def cell_means(cam: np.ndarray, inner: tuple[int, int, int, int], size: tuple[int, int],
               grid: tuple[int, int]) -> np.ndarray:
    """Mean activation per cell. ``inner`` = (x0, y0, x1, y1) of the panel inside the crop
    (the crop has a context margin); ``size`` = (width, height) of the crop."""
    w, h = size
    full = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = inner
    panel = full[y0:y1, x0:x1]
    rows, cols = cell_grid(panel.shape[1], panel.shape[0], grid)
    return cv2.resize(panel, (cols, rows), interpolation=cv2.INTER_AREA)


def affected_cells(means: np.ndarray, threshold: float) -> tuple[list[str], float]:
    hit = means > threshold
    names = [cell_name(r, c) for r, c in zip(*np.where(hit))]
    return names, float(hit.mean())


def draw_cells(crop: np.ndarray, inner: tuple[int, int, int, int], means: np.ndarray, threshold: float) -> np.ndarray:
    """Panel crop with the cell grid; affected cells are outlined in red."""
    out = (cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop).copy()
    x0, y0, x1, y1 = inner
    rows, cols = means.shape
    xs, ys = np.linspace(x0, x1, cols + 1).astype(int), np.linspace(y0, y1, rows + 1).astype(int)
    for x in xs:
        cv2.line(out, (x, y0), (x, y1), (200, 200, 200), 1)
    for y in ys:
        cv2.line(out, (x0, y), (x1, y), (200, 200, 200), 1)
    for r, c in zip(*np.where(means > threshold)):
        cv2.rectangle(out, (xs[c], ys[r]), (xs[c + 1], ys[r + 1]), (0, 0, 255), 2)
    return out
