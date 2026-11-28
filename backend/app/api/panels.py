"""Panels: detail, severity history, maintenance task status, and user feedback."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_panel
from app.api.inspections import file_url, panel_row
from app.database import get_db
from app.models import Feedback, Inspection, MaintenanceTask, Panel, User
from app.models.enums import HealthClass, JobStatus, TaskStatus
from app.schemas.common import FeedbackIn, TaskIn

router = APIRouter(prefix="/panels", tags=["panels"])


def feedback_out(f: Feedback) -> dict:
    return {"id": f.id, "panel_id": f.panel_id, "user_id": f.user_id, "predicted_class": f.predicted_class.value,
            "corrected_class": f.corrected_class.value if f.corrected_class else None, "not_a_panel": f.not_a_panel,
            "comment": f.comment, "status": f.status.value, "created_at": f.created_at, "reviewed_at": f.reviewed_at}


@router.get("/{panel_id}")
def read_panel(panel_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    p = get_panel(panel_id, user, db)
    extra = p.probabilities_json or {}
    return {
        **panel_row(p), "inspection_id": p.inspection_id, "mode": p.inspection.mode.value,
        "probabilities": {k: v for k, v in extra.items() if not k.startswith("_")},
        "model_class": extra.get("_model_class"), "unknown_reason": extra.get("_unknown_reason"),
        "grid_estimated": extra.get("_grid_estimated"), "cell_grid": extra.get("_cell_grid"),
        "affected_cells": p.affected_cells_json or [],
        "delta_t": p.delta_t, "thermal_contrast": extra.get("_thermal_contrast"),
        "fusion_alpha": None if p.fusion_alpha_rgb is None else {"rgb": p.fusion_alpha_rgb, "thermal": p.fusion_alpha_thermal},
        "quad": (p.bbox_rgb_json or p.bbox_thermal_json or {}).get("quad"),
        "images": {"crop_rgb": file_url(p.crop_rgb_path), "crop_thermal": file_url(p.crop_thermal_path),
                   "gradcam_rgb": file_url(p.gradcam_rgb_path), "gradcam_thermal": file_url(p.gradcam_thermal_path),
                   "cells": file_url(extra.get("_cells_path"))},
        "task": None if p.task is None else {"status": p.task.status.value, "assigned_to": p.task.assigned_to,
                                             "notes": p.task.notes, "updated_at": p.task.updated_at},
        "feedback": [feedback_out(f) for f in sorted(p.feedback, key=lambda f: f.created_at)],
    }


@router.get("/{panel_id}/history")
def panel_history(panel_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    """The panel at the same grid position in every finished inspection of the farm (oldest first)."""
    p = get_panel(panel_id, user, db)
    rows = db.execute(
        select(Panel, Inspection).join(Inspection, Panel.inspection_id == Inspection.id)
        .where(Inspection.farm_id == p.inspection.farm_id, Inspection.status == JobStatus.DONE,
               Panel.grid_row == p.grid_row, Panel.grid_col == p.grid_col)
        .order_by(Inspection.created_at)).all()
    return [{"panel_id": q.id, "inspection_id": i.id, "date": i.captured_at or i.created_at, "mode": i.mode.value,
             "predicted_class": q.predicted_class.value, "severity_score": q.severity_score,
             "severity_level": q.severity_level.value, "is_current": q.id == p.id} for q, i in rows]


@router.patch("/{panel_id}/task")
def update_task(panel_id: int, body: TaskIn, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    p = get_panel(panel_id, user, db)
    if p.task is None:
        p.task = MaintenanceTask()
    if body.status is not None:
        try:
            p.task.status = TaskStatus(body.status)
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "status must be open, scheduled or resolved.")
    for field in ("assigned_to", "notes"):
        if field in body.model_fields_set:
            setattr(p.task, field, getattr(body, field))
    db.commit()
    db.refresh(p.task)
    return {"panel_id": p.id, "status": p.task.status.value, "assigned_to": p.task.assigned_to,
            "notes": p.task.notes, "updated_at": p.task.updated_at}


@router.post("/{panel_id}/feedback", status_code=status.HTTP_201_CREATED)
def add_feedback(panel_id: int, body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Report a wrong prediction. The model's result is never changed; the correction is stored
    next to it and waits for an admin to approve or reject it."""
    p = get_panel(panel_id, user, db)
    corrected = None
    if not body.not_a_panel:
        try:
            corrected = HealthClass(body.corrected_class)
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Choose the correct class or tick 'not a panel'.")
        if corrected == HealthClass.UNKNOWN:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Choose one of the five health classes.")
        if corrected == p.predicted_class:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "That is already the predicted class.")
    f = Feedback(panel_id=p.id, user_id=user.id, predicted_class=p.predicted_class, corrected_class=corrected,
                 not_a_panel=body.not_a_panel, comment=(body.comment or "").strip() or None)
    db.add(f)
    db.commit()
    return feedback_out(f)
