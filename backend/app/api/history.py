"""Inspection history of a farm and panel-by-panel comparison of two inspections.

Panels are matched by grid position (row, column). That only works when both inspections show
the same view of the farm, so the comparison carries a layout warning when they do not match.
"""
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_farm, get_inspection
from app.database import get_db
from app.models import Inspection, Panel, User
from app.models.enums import HealthClass, JobStatus

router = APIRouter(tags=["history"])
MARGIN = 2.0                 # severity change smaller than this is "unchanged"
MISMATCH_BELOW = 0.8         # share of grid positions the two inspections must have in common


def _faulty(p: Panel | None) -> bool:
    return p is not None and not p.is_unknown and p.predicted_class != HealthClass.NORMAL


def compare(a: Inspection, b: Inspection) -> dict:
    """Changes from inspection ``a`` (earlier) to ``b`` (later)."""
    pa, pb = {(p.grid_row, p.grid_col): p for p in a.panels}, {(p.grid_row, p.grid_col): p for p in b.panels}
    common = pa.keys() & pb.keys()
    overlap = len(common) / max(len(pa.keys() | pb.keys()), 1)
    rows = []
    for key in sorted(common):
        x, y = pa[key], pb[key]
        if _faulty(y) and not _faulty(x):
            change = "new_fault"
        elif _faulty(x) and not _faulty(y):
            change = "resolved" if not y.is_unknown else "unchanged"
        elif _faulty(x) and _faulty(y):
            d = y.severity_score - x.severity_score
            change = "worsened" if d > MARGIN else "improved" if d < -MARGIN else "unchanged"
        else:
            change = "unchanged"
        rows.append({"grid_row": key[0], "grid_col": key[1], "change": change,
                     "before": {"panel_id": x.id, "panel_code": x.panel_code, "predicted_class": x.predicted_class.value,
                                "severity_score": x.severity_score, "severity_level": x.severity_level.value},
                     "after": {"panel_id": y.id, "panel_code": y.panel_code, "predicted_class": y.predicted_class.value,
                               "severity_score": y.severity_score, "severity_level": y.severity_level.value}})
    counts = Counter(r["change"] for r in rows)
    return {"a": a.id, "b": b.id, "matched_panels": len(common), "only_in_a": len(pa.keys() - pb.keys()),
            "only_in_b": len(pb.keys() - pa.keys()), "layout_overlap": round(overlap, 3),
            "warning": None if overlap >= MISMATCH_BELOW else "Layout mismatch - comparison may be inaccurate.",
            "counts": {k: counts.get(k, 0) for k in ("new_fault", "worsened", "improved", "resolved", "unchanged")},
            "health_score": {"before": a.health_score, "after": b.health_score},
            "changes": [r for r in rows if r["change"] != "unchanged"]}


@router.get("/farms/{farm_id}/history")
def farm_history(farm_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Finished inspections, oldest first, with the counts needed for the timeline chart."""
    farm = get_farm(farm_id, user, db)
    rows = db.scalars(select(Inspection).where(Inspection.farm_id == farm_id, Inspection.status == JobStatus.DONE)
                      .order_by(Inspection.created_at)).all()
    out = []
    for i in rows:
        out.append({"id": i.id, "mode": i.mode.value, "date": i.captured_at or i.created_at, "created_at": i.created_at,
                    "total_panels": i.total_panels, "healthy_count": i.healthy_count, "health_score": i.health_score,
                    "class_counts": dict(Counter(p.predicted_class.value for p in i.panels)),
                    "level_counts": dict(Counter(p.severity_level.value for p in i.panels))})
    return {"farm_id": farm.id, "farm_name": farm.name, "inspections": out}


@router.get("/farms/{farm_id}/compare")
def farm_compare(farm_id: int, a: int, b: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    get_farm(farm_id, user, db)
    ia, ib = get_inspection(a, user, db), get_inspection(b, user, db)
    if ia.farm_id != farm_id or ib.farm_id != farm_id or a == b:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose two different inspections of this farm.")
    if ia.status != JobStatus.DONE or ib.status != JobStatus.DONE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Both inspections must be finished.")
    if ia.created_at > ib.created_at:
        ia, ib = ib, ia
    return compare(ia, ib)
