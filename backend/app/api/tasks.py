"""Maintenance tasks still to do, across the user's farms (dashboard "Needs attention").

Only each farm's LATEST finished inspection counts: a panel from an older inspection has been
inspected again since, and its newer result (and task) replaces it.
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.database import get_db
from app.models import Farm, Inspection, MaintenanceTask, Panel, User
from app.models.enums import JobStatus, SeverityLevel, TaskStatus, UserRole

router = APIRouter(tags=["tasks"])
LEVELS = [l.value for l in SeverityLevel]


@router.get("/tasks")
def open_tasks(levels: str = Query("critical,high", description="comma-separated severity levels"),
               limit: int = Query(8, ge=1, le=100),
               user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Open or scheduled tasks of the given severity levels, highest priority first, plus the
    number of open / scheduled tasks per level (all levels) for the summary."""
    wanted = [l for l in levels.split(",") if l in LEVELS] or ["critical", "high"]
    latest = (select(Inspection.farm_id, func.max(Inspection.id).label("iid"))
              .where(Inspection.status == JobStatus.DONE).group_by(Inspection.farm_id).subquery())
    base = (select(Panel, Inspection, Farm, MaintenanceTask)
            .join(MaintenanceTask, MaintenanceTask.panel_id == Panel.id)
            .join(Inspection, Inspection.id == Panel.inspection_id)
            .join(latest, latest.c.iid == Inspection.id)
            .join(Farm, Farm.id == Inspection.farm_id)
            .where(MaintenanceTask.status != TaskStatus.RESOLVED))
    if user.role != UserRole.ADMIN:
        base = base.where(Farm.owner_id == user.id)
    rows = db.execute(base).all()
    counts = {l: 0 for l in LEVELS}
    for p, *_ in rows:
        counts[p.severity_level.value] += 1
    picked = sorted((r for r in rows if r[0].severity_level.value in wanted),
                    key=lambda r: (-r[0].priority_score, -r[0].severity_score))
    return {
        "levels": wanted,
        "counts": counts,
        "total": sum(counts[l] for l in wanted),
        "tasks": [{"panel_id": p.id, "panel_code": p.panel_code, "grid_row": p.grid_row, "grid_col": p.grid_col,
                   "farm_id": f.id, "farm_name": f.name, "inspection_id": i.id, "date": i.captured_at or i.created_at,
                   "predicted_class": p.predicted_class.value, "severity_level": p.severity_level.value,
                   "severity_score": p.severity_score, "priority_score": p.priority_score,
                   "trend": p.trend.value if p.trend else None, "status": t.status.value,
                   "recommendation": p.recommendation} for p, i, f, t in picked[:limit]],
    }
