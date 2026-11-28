"""Stage 3 - panel detection and panel numbering.

Five detectors (ml/training/train_detector.py), Ultralytics YOLO11s:
    RGB      segmentation; outlines panel ARRAYS -> four-corner outline per array, later split
             into panels by cell_splitter.split_array (top-down drone photos)
    panel    detection; one upright box per single panel in an RGB photo from any viewpoint
             (ground, rooftop, close-up, drone)
    panel_obb oriented boxes (YOLO11s-OBB); one TILTED box per single panel in an RGB photo,
             merged with the upright panel boxes by combine_panels
    thermal  detection; one upright box per single panel (grayscale input)
    thermal_obb oriented boxes (YOLO11s-OBB); one TILTED box per single thermal panel, merged
             with the upright thermal boxes by combine_panels

Numbering: regions are grouped into rows by their centre height and sorted left to right.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ml.pipeline.cell_splitter import mask_quad, order_quad, quad_size
from ml.pipeline.preprocess import WEIGHTS, gray3


@dataclass
class Region:
    quad: np.ndarray      # TL, TR, BR, BL (long side first) in image pixels
    conf: float
    kind: str             # "array", "panel", "outline" (edge-checked corners) or "image" (whole image)


@lru_cache(maxsize=8)     # five detectors in use: a smaller cache reloaded them from disk when RGB and thermal inspections alternate
def _model(rel_path: str):
    from ultralytics import YOLO
    return YOLO(str(WEIGHTS / rel_path))


def detect_arrays(bgr: np.ndarray, cfg: dict, weights: dict) -> list[Region]:
    """Panel arrays in an RGB image, as four-corner outlines of the predicted masks."""
    d = cfg["detection"]
    r = _model(weights["det_rgb"]).predict(bgr, conf=d["conf_threshold"], iou=d["iou_threshold"],
                                           imgsz=d["rgb_imgsz"], max_det=d["max_det"], verbose=False)[0]
    out = []
    if r.masks is None:
        return out
    for poly, conf in zip(r.masks.xy, r.boxes.conf.tolist()):
        if len(poly) < 4:
            continue
        quad = order_quad(mask_quad(poly))
        if min(quad_size(quad)) >= d["min_side_px"]:
            out.append(Region(quad, float(conf), "array"))
    return out


def _boxes(weight: str, img: np.ndarray, imgsz: int, d: dict, conf: float | None = None,
           min_side: float | None = None) -> list[Region]:
    r = _model(weight).predict(img, conf=conf or d["conf_threshold"], iou=d["iou_threshold"],
                               imgsz=imgsz, max_det=d["max_det"], verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        if min(x2 - x1, y2 - y1) >= (min_side or d["min_side_px"]):
            out.append(Region(order_quad(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])), float(conf), "panel"))
    return out


def detect_thermal_panels(gray: np.ndarray, cfg: dict, weights: dict) -> list[Region]:
    """Single panels in a grayscale thermal image, as upright boxes."""
    d = cfg["detection"]
    return _boxes(weights["det_thermal"], gray3(gray), d["thermal_imgsz"], d)


def detect_rgb_panels(bgr: np.ndarray, cfg: dict, weights: dict) -> list[Region]:
    """Single panels in an RGB photo taken from any viewpoint, as upright boxes."""
    d = cfg["detection"]
    return _boxes(weights["det_panel"], bgr, d["panel_imgsz"], d, d["panel_conf"], d["panel_min_side_px"])


def _obb(weight: str, img: np.ndarray, imgsz: int, d: dict, conf: float, min_side: float) -> list[Region]:
    """Tilted boxes from a YOLO-OBB model, as four-corner outlines."""
    r = _model(weight).predict(img, conf=conf, iou=d["iou_threshold"], imgsz=imgsz, max_det=d["max_det"], verbose=False)[0]
    out = []
    if r.obb is None:
        return out
    for q, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist()):
        quad = order_quad(q.astype(np.float32))
        if min(quad_size(quad)) >= min_side:
            out.append(Region(quad, float(c), "panel"))
    return out


def detect_rgb_panels_obb(bgr: np.ndarray, cfg: dict, weights: dict) -> list[Region]:
    """Single panels in an RGB photo as TILTED boxes (YOLO11s-OBB, det_panel_obb): each panel's
    own rotated rectangle, so in oblique photos a box no longer covers parts of its neighbours."""
    d = cfg["detection"]
    return _obb(weights["det_panel_obb"], bgr, d["panel_imgsz"], d, d["panel_conf"], d["panel_min_side_px"])


def detect_thermal_panels_obb(gray: np.ndarray, cfg: dict, weights: dict) -> list[Region]:
    """Single panels in a grayscale thermal image as TILTED boxes (YOLO11s-OBB, det_thermal_obb):
    in drone views with diagonal rows each panel gets its own rotated rectangle."""
    d = cfg["detection"]
    return _obb(weights["det_thermal_obb"], gray3(gray), d["thermal_imgsz"], d, d["conf_threshold"], d["min_side_px"])


def _poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = cv2.convexHull(a.astype(np.float32)), cv2.convexHull(b.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return float(inter / max(cv2.contourArea(a) + cv2.contourArea(b) - inter, 1e-6))


def drop_group_boxes(tilted: list[Region], upright: list[Region], group_min: int = 2) -> list[Region]:
    """In crowded oblique scenes the tilted detector sometimes puts ONE box over a whole row or
    array. Such a box holds the centres of several (>= group_min) much smaller upright panel
    boxes; it is dropped, and combine_panels then uses those upright boxes instead."""
    def is_group(t: Region) -> bool:
        q = t.quad.astype(np.float32)
        a = cv2.contourArea(q)
        inside = [u for u in upright if cv2.contourArea(u.quad.astype(np.float32)) < 0.5 * a and
                  cv2.pointPolygonTest(q, tuple(map(float, u.quad.mean(0))), False) >= 0]
        return len(inside) >= group_min
    return [t for t in tilted if not is_group(t)]


def is_closeup(upright: list[Region], shape, share: float = 0.15) -> bool:
    """True when the upright detector found a panel filling a large part of the frame (a close-up).
    The tilted thermal detector learnt drone views only (small panels) and boxes pieces of
    close-up panels, so close-ups keep their upright boxes."""
    h, w = shape[:2]
    return any(cv2.contourArea(u.quad.astype(np.float32)) > share * h * w for u in upright)


def tilted_trusted(tilted: list[Region], upright: list[Region], rel: float = 0.6) -> bool:
    """Should the tilted boxes be used for this photo at all? No when the tilted detector is
    clearly unsure about the whole scene: its median score is below ``rel`` x the upright
    detector's. Seen on close, steep rooftop photos (grey half-cut panels) that the tilted
    model has no training photos of: few low-score boxes that each span a row or two panels,
    while the upright detector boxes every panel with high scores. On the held-out photos this
    switches 7 of 843 images and leaves F1 unchanged (docs/Data_Pipeline.md 16)."""
    if not tilted:
        return False
    if not upright:
        return True
    return float(np.median([t.conf for t in tilted])) >= rel * float(np.median([u.conf for u in upright]))


def combine_panels(tilted: list[Region], upright: list[Region], iou_max: float = 0.3) -> list[Region]:
    """One region per panel from both single-panel detectors, most trusted first:
        1. four-corner outlines checked against the image edges (kind "outline", either detector)
        2. tilted boxes (det_panel_obb): the panel's own rotated rectangle
        3. upright boxes (det_panel): only for panels nothing above found
    A candidate is skipped when it is the same panel as a kept region or straddles one: its centre
    lies inside a kept region, it contains a kept region's centre, or they overlap (IoU >= iou_max).
    Measured on held-out photos: compare_panel_detectors.py."""
    tiers = [[r for r in tilted + upright if r.kind == "outline"],
             [r for r in tilted if r.kind != "outline"],
             [r for r in upright if r.kind != "outline"]]
    out: list[Region] = []
    for tier in tiers:
        for reg in sorted(tier, key=lambda x: -x.conf):
            q = np.asarray(reg.quad, np.float32)
            c = tuple(map(float, q.mean(0)))
            if any(cv2.pointPolygonTest(o.quad.astype(np.float32), c, False) >= 0 or
                   cv2.pointPolygonTest(q, tuple(map(float, o.quad.mean(0))), False) >= 0 or
                   _poly_iou(q, o.quad) >= iou_max for o in out):
                continue
            out.append(reg)
    return out


def match_fraction(a: list[np.ndarray], b: list[np.ndarray], iou_min: float) -> tuple[float, float]:
    """Share of outlines in ``a`` that overlap one in ``b`` (bounding-box IoU >= iou_min), and back."""
    if not a or not b:
        return 0.0, 0.0
    A = np.array([[*q.min(0), *q.max(0)] for q in a])
    B = np.array([[*q.min(0), *q.max(0)] for q in b])
    x0, y0 = np.maximum(A[:, None, 0], B[None, :, 0]), np.maximum(A[:, None, 1], B[None, :, 1])
    x1, y1 = np.minimum(A[:, None, 2], B[None, :, 2]), np.minimum(A[:, None, 3], B[None, :, 3])
    inter = (x1 - x0).clip(0) * (y1 - y0).clip(0)
    area = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])
    iou = inter / (area(A)[:, None] + area(B)[None, :] - inter + 1e-9)
    ok = iou >= iou_min
    return float(ok.any(1).mean()), float(ok.any(0).mean())


def sort_into_rows(quads: list[np.ndarray], band: float) -> list[list[int]]:
    """Indices grouped into rows (top to bottom), each row sorted left to right."""
    if not quads:
        return []
    c = np.array([q.mean(0) for q in quads])
    heights = np.array([q[:, 1].max() - q[:, 1].min() for q in quads])
    tol, rows = band * float(np.median(heights)), []
    for i in np.argsort(c[:, 1]):
        if rows and abs(c[i, 1] - np.mean([c[j, 1] for j in rows[-1]])) <= tol:
            rows[-1].append(int(i))
        else:
            rows.append([int(i)])
    return [sorted(r, key=lambda j: c[j, 0]) for r in rows]
