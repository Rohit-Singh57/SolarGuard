"""Stage 4 - straighten each detected region, split arrays into panels, number the cells.

Array -> panels
    The RGB detector outlines whole panel arrays (rows / tables). An array is warped to an
    upright rectangle and the panel frame lines are located from projection profiles:
    RGB      frames are bright and colourless  -> "whiteness" profile
    thermal  frames are cooler than the glass  -> inverted-intensity profile
    Evenly spaced peaks give the panel grid. If no regular grid is found, the array is cut
    into near-square tiles instead and the panels are flagged ``grid_estimated = False``.

Panel -> cells
    Classification is per panel. The cell grid (default 6 x 10) only localises the fault:
    Grad-CAM is averaged per cell (explain.py). Cells are named R<row>C<col>, e.g. P07-R2C5.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks


# ------------------------------------------------------------------ geometry helpers
def order_quad(pts: np.ndarray, long_first: bool = True) -> np.ndarray:
    """4 corners -> TL, TR, BR, BL. With ``long_first`` the first edge (TL-TR) is a long edge,
    so a warp lays the region flat; without it the corners keep their position in the image,
    so a warp keeps the region the way up it appears in the photo."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]      # clockwise on screen
    pts = np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)                    # start at top-left
    if long_first and np.linalg.norm(pts[1] - pts[0]) < np.linalg.norm(pts[2] - pts[1]):
        pts = np.roll(pts, -1, axis=0)
    return pts


def quad_size(quad: np.ndarray) -> tuple[int, int]:
    w = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    h = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    return max(int(round(w)), 2), max(int(round(h)), 2)


def warp(img: np.ndarray, quad: np.ndarray, size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Perspective-warp ``quad`` to an upright rectangle. Returns (image, 3x3 matrix)."""
    w, h = size or quad_size(quad)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), M


def unwarp_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), np.linalg.inv(M)).reshape(-1, 2)


def mask_quad(poly: np.ndarray) -> np.ndarray:
    """Four-corner outline of a detected mask that follows perspective.

    A rotated rectangle cannot describe an array photographed at an angle (it becomes a
    trapezoid), so the convex hull is simplified to four corners. If that does not give a
    sensible quadrilateral, the rotated rectangle is used."""
    pts = np.asarray(poly, np.float32).reshape(-1, 2)
    rect = cv2.boxPoints(cv2.minAreaRect(pts))
    hull = cv2.convexHull(pts)
    area = cv2.contourArea(hull)
    if len(hull) < 4 or area <= 0:
        return rect
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(approx) == 4:
            ok = cv2.isContourConvex(approx.astype(np.float32)) and cv2.contourArea(approx) >= 0.8 * area
            return approx.astype(np.float32) if ok else rect
        if len(approx) < 4:
            break
    return rect


def grow_quad(quad: np.ndarray, margin: float) -> np.ndarray:
    """Enlarge a quad about its centre by ``margin`` (0.1 = 10% on each side)."""
    c = quad.mean(0)
    return (c + (quad - c) * (1 + 2 * margin)).astype(np.float32)


# ------------------------------------------------------------------ array -> panels
def _lineness(rect: np.ndarray, modality: str) -> np.ndarray:
    """Per-pixel score that is high on panel frame lines. rect is BGR (rgb) or gray (thermal)."""
    if modality == "rgb":
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV).astype(np.float32)
        return hsv[..., 2] / 255 * (1 - hsv[..., 1] / 255)          # bright and colourless
    g = rect if rect.ndim == 2 else cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    return 1 - g.astype(np.float32) / 255                           # cooler than the glass


def _lines_1d(profile: np.ndarray, min_gap: float, max_cv: float, rel_prominence: float) -> list[float] | None:
    """Interior frame-line positions along one axis, or None if they are not evenly spaced."""
    n = len(profile)
    if n < 3 * min_gap:
        return []                                                   # too short to hold two panels
    k = int(max(min_gap, 5)) | 1
    p = profile - cv2.blur(profile.reshape(1, -1).astype(np.float32), (k * 3, 1)).ravel()   # remove slow trend
    p = cv2.GaussianBlur(p.reshape(1, -1), (5, 1), 0).ravel()
    peaks, prop = find_peaks(p, distance=max(int(min_gap), 1), prominence=1e-6)
    if len(peaks) == 0:
        return None
    prom = prop["prominences"]
    strong = np.sort(prom)[-min(len(prom), 3):].mean()              # typical strength of a real frame line
    peaks = peaks[(prom >= rel_prominence * strong) & (peaks > min_gap * 0.5) & (peaks < n - min_gap * 0.5)]
    if len(peaks) == 0:
        return None
    gaps = np.diff(np.r_[0, peaks, n])
    pitch = np.median(gaps)
    if gaps.std() / max(gaps.mean(), 1e-6) <= max_cv:
        return [float(x) for x in peaks]
    # Some lines missed or some extra: rebuild an even grid from the median pitch and accept it
    # only if most of its lines sit on a detected peak.
    count = int(round(n / pitch))
    if count < 2:
        return None
    grid = np.arange(1, count) * n / count
    hit = np.mean([np.min(np.abs(peaks - g)) < 0.2 * n / count for g in grid])
    if hit >= 0.7:
        return [float(g) for g in grid]
    # Photos taken at an angle: the outline is not exact, so the panels are not equally wide
    # after straightening. Accept a few clearly strong lines that leave room for whole panels.
    keep = [x for x in peaks if p[x] >= 0.6 * max(p[peaks].max(), 1e-6)]
    gaps = np.diff(np.r_[0, keep, n])
    if 1 <= len(keep) <= 8 and gaps.min() >= 0.8 * min_gap:
        return [float(x) for x in keep]
    return None


@dataclass
class PanelCell:
    row: int                 # 1-based position inside its array
    col: int
    quad: np.ndarray         # TL, TR, BR, BL in the ORIGINAL image
    grid_estimated: bool     # True = frame lines were found; False = fallback tiling


def split_array(img: np.ndarray, quad: np.ndarray, modality: str, cfg: dict) -> list[PanelCell]:
    """Split one detected array into panels. ``img`` is BGR for rgb, gray for thermal."""
    quad = order_quad(quad)
    rect, M = warp(img, quad)
    h, w = rect.shape[:2]
    score = _lineness(rect, modality)
    inner = score[int(h * 0.08):max(int(h * 0.92), 1), int(w * 0.02):max(int(w * 0.98), 1)]
    min_gap = max(cfg["min_panel_px"], 0.15 * h)
    xs = _lines_1d(inner.mean(0), min_gap, cfg["max_spacing_cv"], cfg["rel_prominence"])
    ys = _lines_1d(score.mean(1), max(cfg["min_panel_px"], 0.25 * h), cfg["max_spacing_cv"], cfg["rel_prominence"])
    found = xs is not None and ys is not None
    if xs is not None:
        xs = [x + int(w * 0.02) for x in xs]
    if not found:                                                   # fallback: near-square tiles
        nx = max(int(round(w / h)), 1)
        xs, ys = [w * i / nx for i in range(1, nx)], []
    xe, ye = [0.0, *xs, float(w)], [0.0, *ys, float(h)]
    out = []
    for r in range(len(ye) - 1):
        for c in range(len(xe) - 1):
            corners = [[xe[c], ye[r]], [xe[c + 1], ye[r]], [xe[c + 1], ye[r + 1]], [xe[c], ye[r + 1]]]
            out.append(PanelCell(r + 1, c + 1, unwarp_points(corners, M), found))
    return out


def smooth_share(gray: np.ndarray) -> float:
    """Share of the image that is smooth (low local gradient after a contrast stretch).

    Panels are large smooth areas between frame lines; grass, soil and gravel are busy texture.
    Used to accept a close-up thermal photo that the detector missed: close-ups score about
    0.5-0.9, ground without panels 0.0-0.1 (measured, docs/Data_Pipeline.md)."""
    g = cv2.resize(gray, (320, max(int(320 * gray.shape[0] / gray.shape[1]), 1))).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    lo, hi = np.percentile(g, [2, 98])
    g = ((g - lo) / max(hi - lo, 1.0) * 255).astype(np.float32)
    mag = cv2.blur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (9, 9))
    return float((mag < 40).mean())


# ------------------------------------------------------------------ panel -> cells
def cell_grid(width: int, height: int, grid: tuple[int, int]) -> tuple[int, int]:
    """(rows, cols) for a crop: the longer grid dimension follows the longer crop side."""
    a, b = sorted(grid)
    return (a, b) if width >= height else (b, a)


def cell_name(r: int, c: int) -> str:
    return f"R{r + 1}C{c + 1}"
