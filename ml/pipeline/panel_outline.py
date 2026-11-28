"""Tilted panel outlines from the upright boxes of the single-panel detector (RGB).

det_panel draws an UPRIGHT box per panel. In an oblique photo (rooftop, ground, tilted
drone) panels are rotated and foreshortened, and the smallest upright box around one panel
also covers parts of 2-3 neighbours. Here each box is turned into a four-corner outline of
the panel itself:

  1. look at a window 20% larger than the box (the panel may run a little past the box);
  2. separate the panel surface from the frames / gaps around it, with two cues:
       colour      blue cells are saturated, aluminium frames and gaps are grey / white;
       brightness  dark cells vs bright frames, keeping only LONG bright lines (frames),
                   not the dots that the thin cell grid lines leave after thresholding;
  3. take the region under the box centre and fit a four-corner outline (follows perspective);
  4. accept it only if it is clearly one panel: the region fills >= 85% of the outline, the
     outline is 30-110% of the box area, it is not cut by the search window (cut by the photo
     border is fine: the panel continues outside the photo), and EVERY side lies on a real
     panel border (the image steps the same way from inside to outside along >= 70% of the
     side). Shape rules alone could not tell a good outline from one cutting through the
     cells (measured on the uploads); the edge check can.

If no cue gives a clean outline the original box is kept, so nothing is lost, unless its
centre lies inside an outline that was found (same panel, or a box straddling two panels).
Outlines covering the same panel twice are reduced to one (higher detector score).
Outlines found here are marked kind="outline" (checked against the image's edges);
detector.combine_panels trusts them before any detector box.
"""
from __future__ import annotations

import cv2
import numpy as np

from ml.pipeline.cell_splitter import order_quad

SIDE = 320            # every window is analysed at this size, so the thresholds are scale-free


def _masks(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Candidate 'panel surface' masks (uint8 0 / 255)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    val = cv2.GaussianBlur(hsv[..., 2], (3, 3), 0)
    out = []
    t, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t > 25:                                           # the photo has coloured (blue) cells at all
        out.append(("colour", m))
    _, bright = cv2.threshold(val, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    long_ids = [i for i in range(1, n) if max(st[i, 2], st[i, 3]) >= 0.25 * SIDE]
    frames = np.isin(lab, long_ids).astype(np.uint8) * 255
    out.append(("brightness", 255 - frames))
    return out


def refine_quad(bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Four-corner outline of the panel at the centre of an upright box, or None."""
    (bx0, by0), (bx1, by1) = box.min(0), box.max(0)
    if min(bx1 - bx0, by1 - by0) < 24:
        return None
    H, W = bgr.shape[:2]
    px, py = 0.2 * (bx1 - bx0), 0.2 * (by1 - by0)
    x0, y0 = max(int(bx0 - px), 0), max(int(by0 - py), 0)
    x1, y1 = min(int(np.ceil(bx1 + px)), W), min(int(np.ceil(by1 + py)), H)
    crop = bgr[y0:y1, x0:x1]
    s = SIDE / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max(int(crop.shape[0] * s), 1)), interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]
    cx, cy = int(((bx0 + bx1) / 2 - x0) * s), int(((by0 + by1) / 2 - y0) * s)
    r = max(2, int(min(h, w) * 0.06))
    # window sides that are NOT the photo border: an outline touching them is cut off
    inner = {"left": x0 > 0, "top": y0 > 0, "right": x1 < W, "bottom": y1 < H}
    for _, m in _masks(crop):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))           # cut thin bridges
        _, lab = cv2.connectedComponents(m, connectivity=4)
        ids, cnt = np.unique(lab[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r], return_counts=True)
        cnt, ids = cnt[ids > 0], ids[ids > 0]
        if not len(ids):
            continue
        comp = (lab == ids[cnt.argmax()]).astype(np.uint8)
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))      # fill cell-line holes
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        quad = None
        for eps in (0.02, 0.03, 0.05, 0.08):
            a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(a) == 4:
                quad = a.reshape(4, 2).astype(np.float32)
                break
        if quad is None:
            quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
        area = cv2.contourArea(quad)
        fill = cv2.contourArea(c) / max(area, 1.0)
        share = area / ((bx1 - bx0) * (by1 - by0) * s * s)
        cut = ((inner["left"] and (quad[:, 0] <= 1).any()) or (inner["top"] and (quad[:, 1] <= 1).any())
               or (inner["right"] and (quad[:, 0] >= w - 2).any()) or (inner["bottom"] and (quad[:, 1] >= h - 2).any()))
        if fill >= 0.85 and 0.3 <= share <= 1.1 and not cut and _edges_supported(crop, quad, inner):
            return order_quad(quad / s + [x0, y0]).astype(np.float32)
    return None


def _edges_supported(crop: np.ndarray, quad: np.ndarray, inner: dict, min_consistent: float = 0.7,
                     min_step: float = 10.0) -> bool:
    """Every side of the outline must lie on a real panel border: just inside vs just outside the
    side, the image changes the same way along most of its length (dark cells -> bright frame, or
    blue cells -> grey frame). A side cutting through the cells has no such consistent step.
    Sides on the photo border are not checked (the panel continues outside the photo)."""
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    chans = [cv2.GaussianBlur(hsv[..., k], (5, 5), 0) for k in (1, 2)]          # saturation, brightness
    q = order_quad(quad)
    centre = q.mean(0)
    sides = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    if sides.min() < 0.15 * sides.max():
        return False
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        on_border = all((not inner["left"] and p[0] <= 2) or (not inner["top"] and p[1] <= 2) or
                        (not inner["right"] and p[0] >= w - 3) or (not inner["bottom"] and p[1] >= h - 3) for p in (a, b))
        if on_border:
            continue
        t = np.linspace(0.1, 0.9, 40)[:, None]
        pts = a + t * (b - a)
        nrm = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) + 1e-9)
        if nrm @ (centre - (a + b) / 2) > 0:                                     # make it point outwards
            nrm = -nrm
        best = 0.0
        for ch in chans:
            def at(P):
                xi, yi = np.clip(P[:, 0], 0, w - 1).astype(int), np.clip(P[:, 1], 0, h - 1).astype(int)
                return ch[yi, xi]
            diff = at(pts + 5 * nrm) - at(pts - 5 * nrm)                          # outside - inside
            med = np.median(diff)
            consistent = np.mean(np.sign(diff) == np.sign(med)) if med else 0.0
            if abs(med) >= min_step:
                best = max(best, consistent)
        if best < min_consistent:
            return False
    return True


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(inter / max(cv2.contourArea(a) + cv2.contourArea(b) - inter, 1e-6))


def refine_tilted(bgr: np.ndarray, regions: list, min_iou: float = 0.6) -> list:
    """Tilted boxes are rotated RECTANGLES; a panel seen at an angle is a slanted four-sided
    shape. Where the outline search above finds the panel's own four corners (all checks passed)
    and they agree with the tilted box (IoU >= min_iou), the corners replace the box."""
    out = []
    for reg in regions:
        q = refine_quad(bgr, np.asarray(reg.quad, np.float32))
        out.append(type(reg)(q, reg.conf, "outline") if q is not None and _iou(q, reg.quad) >= min_iou else reg)
    return out


def refine_regions(bgr: np.ndarray, regions: list, iou_max: float = 0.5) -> tuple[list, int]:
    """Replace each upright box by the panel's own outline where one is found; drop duplicates.
    A box that could not be refined is dropped too when its centre lies inside an outline that
    was found (it is the same panel, or a box straddling two panels). Returns (regions, n refined)."""
    refined, plain = [], []
    for reg in sorted(regions, key=lambda x: -x.conf):
        q = refine_quad(bgr, np.asarray(reg.quad, np.float32))
        if q is None:
            plain.append(reg)
        elif all(_iou(q, o.quad) < iou_max for o in refined):
            refined.append(type(reg)(q, reg.conf, "outline"))
    out = list(refined)
    for reg in plain:
        c = tuple(map(float, np.asarray(reg.quad).mean(0)))
        inside = any(cv2.pointPolygonTest(o.quad.astype(np.float32), c, False) >= 0 for o in refined)
        if not inside and all(_iou(np.asarray(reg.quad, np.float32), o.quad) < iou_max for o in out):
            out.append(reg)
    return out, len(refined)
