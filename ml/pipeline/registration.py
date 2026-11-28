"""RGB <-> thermal alignment for the fusion model.

Current scope: the two images must already show the SAME frame (as in the DM-PV pairs the
fusion model was trained on, and as dual-camera drones can export). The thermal image is
resized to the RGB image size, so one set of panel outlines is valid for both.

Not implemented: correcting a different field of view or offset between the two cameras
(image-level homography). Pairs that are not pre-aligned will give wrong thermal crops; this
is a stated limitation.
"""
from __future__ import annotations

import cv2
import numpy as np


def align_thermal_to_rgb(thermal: np.ndarray, rgb_shape: tuple[int, ...]) -> np.ndarray:
    h, w = rgb_shape[:2]
    if thermal.shape[:2] == (h, w):
        return thermal
    return cv2.resize(thermal, (w, h), interpolation=cv2.INTER_LINEAR)
