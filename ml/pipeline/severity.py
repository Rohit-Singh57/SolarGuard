"""Stages 9-10 - severity score, level, recommended action, and the base priority.

Severity (blueprint Section 11) says how bad the fault is; confidence is separate.
    RGB-only:          S = 100 * w_c * (0.4 + 0.6*A)
    Thermal / Fusion:  S = 100 * w_c * (0.3 + 0.4*A + 0.3*T)
w_c = class weight, A = affected area (0-1, from Grad-CAM cells), T = thermal factor (0-1).

Priority here = severity + the "spreading" bonus (>= 2 neighbouring panels with the same
fault). The "persistent" and "worsening" bonuses need the previous inspection, so the backend
adds them (blueprint Section 12).
"""
from __future__ import annotations

ACTIONS = {   # class -> (low / medium severity, high / critical severity)
    "soiled": ("Schedule routine cleaning.", "Clean within 48 hours."),
    "shading": ("Remove debris or trim vegetation.", "Remove the obstruction immediately."),
    "physical_damage": ("Visual inspection; monitor the panel.", "Isolate and replace the panel."),
    "hotspot": ("Check connectors and bypass diode.", "Disconnect the string; technician visit."),
}


def severity_score(cls: str, area: float, thermal_factor: float | None, cfg: dict) -> float:
    w = cfg["class_weights"][cls]
    if thermal_factor is None:
        k = cfg["rgb"]
        s = w * (k["base"] + k["area"] * area)
    else:
        k = cfg["thermal"]
        s = w * (k["base"] + k["area"] * area + k["delta_t"] * thermal_factor)
    return round(100 * s, 1)


def severity_level(score: float, cls: str, cfg: dict) -> str:
    if cls == "normal" or score <= 0:
        return "healthy"
    for name in ("low", "medium", "high", "critical"):
        if score <= cfg["levels"][name]:
            return name
    return "critical"


def recommendation(cls: str, level: str, is_unknown: bool) -> str:
    if is_unknown:
        return "Manual inspection required."
    if cls == "normal":
        return "No action needed."
    return ACTIONS[cls][1 if level in ("high", "critical") else 0]


def add_priority(panels: list[dict], cfg: dict) -> None:
    """Sets ``priority_score`` in place. Neighbours = panels one grid step away (8-neighbourhood)."""
    at = {(p["grid_row"], p["grid_col"]): p for p in panels}
    for p in panels:
        if p["is_unknown"] or p["predicted_class"] == "normal":
            p["priority_score"] = 0.0
            continue
        same = sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc)
                   and (q := at.get((p["grid_row"] + dr, p["grid_col"] + dc))) is not None
                   and not q["is_unknown"] and q["predicted_class"] == p["predicted_class"])
        bonus = cfg["spreading_bonus"] if same >= cfg["spreading_min_neighbours"] else 0
        p["priority_score"] = float(min(p["severity_score"] + bonus, 100.0))
