"""Admin: user management, review user corrections, feedback statistics, export approved corrections.

An account becomes admin with:  python -m app.make_admin <email>
"""
import csv
import io
import zipfile
from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.api.inspections import file_url
from app.api.panels import feedback_out
from app.config import settings
from app.database import get_db
from app.models import Farm, Feedback, Inspection, Panel, User
from app.models.enums import FeedbackStatus, UserRole
from app.schemas.common import ReviewIn, UserUpdateIn


def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != UserRole.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin access required.")
    return user


router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(admin_user)])


def _label(f: Feedback) -> str:
    return "not_a_panel" if f.not_a_panel else f.corrected_class.value


@router.get("/feedback")
def list_feedback(status_filter: str | None = None, db: Session = Depends(get_db)) -> list[dict]:
    """``status_filter`` = pending | approved | rejected (all when omitted)."""
    q = select(Feedback).order_by(Feedback.created_at.desc())
    if status_filter:
        try:
            q = q.where(Feedback.status == FeedbackStatus(status_filter))
        except ValueError:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unknown status.")
    out = []
    for f in db.scalars(q).all():
        p = f.panel
        out.append({**feedback_out(f), "panel_code": p.panel_code, "inspection_id": p.inspection_id,
                    "farm_name": p.inspection.farm.name, "confidence": p.confidence,
                    "model_version": p.inspection.model_version,
                    "crop_rgb": file_url(p.crop_rgb_path), "crop_thermal": file_url(p.crop_thermal_path)})
    return out


@router.patch("/feedback/{feedback_id}")
def review_feedback(feedback_id: int, body: ReviewIn, admin: User = Depends(admin_user),
                    db: Session = Depends(get_db)) -> dict:
    f = db.get(Feedback, feedback_id)
    if f is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Feedback not found.")
    if body.status not in ("approved", "rejected"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "status must be approved or rejected.")
    f.status, f.reviewed_by, f.reviewed_at = FeedbackStatus(body.status), admin.id, datetime.now(timezone.utc)
    db.commit()
    return feedback_out(f)


@router.get("/feedback/stats")
def feedback_stats(db: Session = Depends(get_db)) -> dict:
    """Corrections per predicted class and the most-confused class pairs (approved corrections)."""
    items = db.scalars(select(Feedback)).all()
    approved = [f for f in items if f.status == FeedbackStatus.APPROVED]
    predicted = dict(db.execute(select(Panel.predicted_class, func.count()).group_by(Panel.predicted_class)).all())
    per_class = Counter(f.predicted_class for f in approved)
    pairs = Counter((f.predicted_class.value, _label(f)) for f in approved)
    return {"total": len(items), "by_status": dict(Counter(f.status.value for f in items)),
            "correction_rate_per_class": {c.value: {"panels": n, "approved_corrections": per_class.get(c, 0),
                                                    "rate_pct": round(100 * per_class.get(c, 0) / n, 2)}
                                          for c, n in predicted.items() if n},
            "confused_pairs": [{"predicted": a, "corrected": b, "count": n} for (a, b), n in pairs.most_common(10)]}


@router.get("/feedback/export")
def export_feedback(db: Session = Depends(get_db)) -> Response:
    """ZIP of approved corrections: images/<label>/... and labels.csv, ready for retraining."""
    approved = db.scalars(select(Feedback).where(Feedback.status == FeedbackStatus.APPROVED)).all()
    buf, table = io.BytesIO(), io.StringIO()
    wr = csv.writer(table)
    wr.writerow(["feedback_id", "panel_id", "inspection_id", "mode", "model_version", "predicted_class",
                 "confidence", "corrected_label", "comment", "rgb_file", "thermal_file"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in approved:
            p, label, names = f.panel, _label(f), {}
            for m, rel in (("rgb", p.crop_rgb_path), ("thermal", p.crop_thermal_path)):
                src = settings.storage_dir / rel if rel else None
                if src and src.is_file():
                    names[m] = f"images/{label}/fb{f.id}_{m}.jpg"
                    z.write(src, names[m])
            wr.writerow([f.id, p.id, p.inspection_id, p.inspection.mode.value, p.inspection.model_version,
                         f.predicted_class.value, p.confidence, label, f.comment or "", names.get("rgb", ""),
                         names.get("thermal", "")])
        z.writestr("labels.csv", table.getvalue())
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="solarguard_feedback.zip"'})


# ---- user management -------------------------------------------------------------------------

def _user_row(u: User, farms: int, inspections: int) -> dict:
    return {"id": u.id, "name": u.name, "email": u.email, "role": u.role.value, "is_active": u.is_active,
            "created_at": u.created_at, "farms": farms, "inspections": inspections}


@router.get("/users")
def list_users(db: Session = Depends(get_db)) -> list[dict]:
    """Every account with its number of farms and inspections."""
    farms = dict(db.execute(select(Farm.owner_id, func.count()).group_by(Farm.owner_id)).all())
    insp = dict(db.execute(select(Inspection.user_id, func.count()).group_by(Inspection.user_id)).all())
    return [_user_row(u, farms.get(u.id, 0), insp.get(u.id, 0))
            for u in db.scalars(select(User).order_by(User.created_at))]


@router.patch("/users/{user_id}")
def update_user(user_id: int, body: UserUpdateIn, admin: User = Depends(admin_user),
                db: Session = Depends(get_db)) -> dict:
    """Make / remove admin, disable / enable. An admin cannot change their own account (no lock-out),
    and the last active admin cannot be removed or disabled."""
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")
    if u.id == admin.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You cannot change your own role or status.")
    losing_admin = u.role == UserRole.ADMIN and u.is_active and (body.role == "user" or body.is_active is False)
    if losing_admin:
        active_admins = db.scalar(select(func.count()).select_from(User)
                                  .where(User.role == UserRole.ADMIN, User.is_active.is_(True)))
        if active_admins <= 1:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "At least one active admin must remain.")
    if body.role is not None:
        u.role = UserRole(body.role)
    if body.is_active is not None:
        u.is_active = body.is_active
    db.commit()
    farms = db.scalar(select(func.count()).select_from(Farm).where(Farm.owner_id == u.id))
    insp = db.scalar(select(func.count()).select_from(Inspection).where(Inspection.user_id == u.id))
    return _user_row(u, farms, insp)
