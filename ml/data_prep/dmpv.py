"""DM-PV paired RGB + thermal dataset helpers.

DM-PV (copied from E:\\v3\\DM-PV-dataset to ml/data/raw/local/dm_pv) has, per scene id:
    images_vis/<id>.jpg   RGB drone photo (1280x1024)
    images_ir/<id>.jpg    thermal photo of the same scene
    labels/<id>.txt       YOLO boxes, class ids per classes.txt
The same box coordinates are used for both images.

Design (SOLARGUARD's own choices):
- Defect boxes are tiny (often ~20 px), so each sample is a context window of at least
  CONTEXT_PX around the box centre, which is roughly one PV module in these frames.
- A window that contains defects of two different SOLARGUARD classes is dropped as ambiguous,
  and so is a window that touches a box with no class in the mapping (held-out labels).
- Boxes of the same class closer than half a window to an already-kept box are skipped
  (they would give near-identical crops).
- Each scene's split is fixed by a hash of its id, so the RGB, thermal and fusion datasets all
  put a scene in the same split (no scene leaks from train into another model's test set).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ml.data_prep.sources import LOCAL

CONTEXT_PX = 128
SPLIT_SHARES = (("train", 0.70), ("val", 0.15), ("test", 0.15))
# Classes that are visible in an ordinary RGB photo (hotspots/diode faults are not).
RGB_VISIBLE = {"soiled", "shading"}


@dataclass
class Window:
    scene: str
    cls: str
    source_label: str
    box: tuple[float, float, float, float]  # normalised cx, cy, w, h of the defect box


def base() -> Path:
    return LOCAL["dm_pv"]


def class_names() -> list[str]:
    return [l.strip() for l in (base() / "classes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def fixed_split(scene: str) -> str:
    """Deterministic train/val/test assignment from the scene id."""
    u = int(hashlib.md5(f"dmpv:{scene}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, share in SPLIT_SHARES:
        acc += share
        if u <= acc:
            return name
    return SPLIT_SHARES[-1][0]


def windows(map_label, remap, img_w: int = 1280, img_h: int = 1024) -> list[Window]:
    names = class_names()
    half_x, half_y = CONTEXT_PX / 2 / img_w, CONTEXT_PX / 2 / img_h
    out: list[Window] = []
    for lbl in sorted((base() / "labels").glob("*.txt")):
        scene = lbl.stem
        if not (base() / "images_vis" / f"{scene}.jpg").exists() or not (base() / "images_ir" / f"{scene}.jpg").exists():
            continue
        boxes = []
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            src = names[int(float(p[0]))]
            boxes.append((src, map_label(src, remap), tuple(float(v) for v in p[1:5])))
        kept: list[Window] = []
        for src, cls, (cx, cy, w, h) in boxes:
            if cls is None:
                continue
            # classes of all boxes whose centre falls inside this window
            inside = {c for _, c, (x, y, _, _) in boxes
                      if abs(x - cx) <= max(half_x, w / 2) and abs(y - cy) <= max(half_y, h / 2)}
            inside.discard(None)
            if len(inside) > 1:
                continue  # ambiguous window
            # Boxes with no class in this mapping (e.g. the held-out "Sunlight Reflection")
            # must not be touched by the window, or the model would learn them as `cls`.
            wx, wy = max(half_x, w / 2), max(half_y, h / 2)
            if any(c is None and abs(x - cx) < wx + bw / 2 and abs(y - cy) < wy + bh / 2
                   for _, c, (x, y, bw, bh) in boxes):
                continue
            if any(k.cls == cls and abs(k.box[0] - cx) < half_x and abs(k.box[1] - cy) < half_y for k in kept):
                continue  # near-duplicate of a kept window
            kept.append(Window(scene, cls, src, (cx, cy, w, h)))
        out += kept
    return out
