"""Inspections: upload image(s), follow progress, read results, farm map and priority list."""
import secrets
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_farm, get_inspection
from app.config import settings
from app.database import get_db
from app.models import Image, Inspection, Panel, User
from app.models.enums import InspectionMode, JobStatus, Modality
from app.services.inspection_runner import remove_files, run_job

router = APIRouter(tags=["inspections"])
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NEEDS = {InspectionMode.RGB: ("rgb",), InspectionMode.THERMAL: ("thermal",), InspectionMode.FUSION: ("rgb", "thermal")}


def file_url(path: str | None) -> str | None:
    return f"/files/{path}" if path else None


def _save(upload: UploadFile, dest: Path) -> None:
    """Stream to disk; stop as soon as the size limit is passed."""
    limit, size = settings.max_upload_mb * 1024 * 1024, 0
    with open(dest, "wb") as f:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                    f"File too large (limit {settings.max_upload_mb} MB).")
            f.write(chunk)
    if size == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty.")


def summary_out(i: Inspection) -> dict:
    return {"id": i.id, "farm_id": i.farm_id, "mode": i.mode.value, "status": i.status.value, "progress": i.progress,
            "stage": i.stage, "error": i.error_msg, "model_version": i.model_version, "captured_at": i.captured_at,
            "created_at": i.created_at, "completed_at": i.completed_at, "total_panels": i.total_panels,
            "healthy_count": i.healthy_count, "health_score": i.health_score}


def panel_row(p: Panel) -> dict:
    return {"id": p.id, "panel_code": p.panel_code, "grid_row": p.grid_row, "grid_col": p.grid_col,
            "predicted_class": p.predicted_class.value, "confidence": p.confidence, "is_unknown": p.is_unknown,
            "severity_score": p.severity_score, "severity_level": p.severity_level.value,
            "affected_area": p.affected_area, "priority_score": p.priority_score,
            "trend": p.trend.value if p.trend else None, "recommendation": p.recommendation,
            "task_status": p.task.status.value if p.task else None}


@router.post("/inspections", status_code=status.HTTP_202_ACCEPTED)
def create_inspection(background: BackgroundTasks, farm_id: int = Form(...), mode: InspectionMode = Form(...),
                      rgb: UploadFile | None = File(None), thermal: UploadFile | None = File(None),
                      captured_at: datetime | None = Form(None),
                      user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Multipart form. ``mode`` = rgb | thermal | fusion; send the image(s) that mode needs.
    Returns at once; poll ``/inspections/{id}/status`` until status is done or failed."""
    get_farm(farm_id, user, db)
    files = {"rgb": rgb, "thermal": thermal}
    for m in NEEDS[mode]:
        if files[m] is None or not files[m].filename:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"The {m} image is required for {mode.value} mode.")
        if Path(files[m].filename).suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unsupported format. Use JPG, PNG or TIFF.")

    insp = Inspection(farm_id=farm_id, user_id=user.id, mode=mode, captured_at=captured_at, stage="queued")
    db.add(insp)
    db.flush()                                              # get the id
    rel = Path("inspections") / f"{insp.id}_{secrets.token_urlsafe(12)}"
    folder = settings.storage_dir / rel / "input"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for m in NEEDS[mode]:
            name = f"{m}{Path(files[m].filename).suffix.lower()}"      # never trust the client's file name
            _save(files[m], folder / name)
            db.add(Image(inspection_id=insp.id, modality=Modality(m), original_path=(rel / "input" / name).as_posix()))
        db.commit()
    except Exception:
        db.rollback()
        import shutil
        shutil.rmtree(settings.storage_dir / rel, ignore_errors=True)
        raise
    background.add_task(run_job, insp.id)
    return summary_out(insp)


@router.get("/inspections/{inspection_id}/status")
def inspection_status(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    i = get_inspection(inspection_id, user, db)
    return {"id": i.id, "status": i.status.value, "progress": i.progress, "stage": i.stage, "error": i.error_msg}


@router.get("/inspections/{inspection_id}")
def read_inspection(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    i = get_inspection(inspection_id, user, db)
    panels = sorted(i.panels, key=lambda p: (p.grid_row, p.grid_col))
    counts: dict[str, int] = {}
    levels: dict[str, int] = {}
    for p in panels:
        counts[p.predicted_class.value] = counts.get(p.predicted_class.value, 0) + 1
        levels[p.severity_level.value] = levels.get(p.severity_level.value, 0) + 1
    return {**summary_out(i), "farm_name": i.farm.name, "class_counts": counts, "level_counts": levels,
            "unknown_count": sum(p.is_unknown for p in panels),
            "images": [{"modality": im.modality.value, "width": im.width, "height": im.height,
                        "original_url": file_url(im.original_path), "annotated_url": file_url(im.annotated_path),
                        "validation": im.validation_json} for im in i.images],
            "panels": [panel_row(p) for p in panels]}


@router.get("/inspections/{inspection_id}/map")
def inspection_map(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Panel outlines (pixels of the uploaded image) with class and severity level, for the farm map."""
    i = get_inspection(inspection_id, user, db)
    base = next((im for im in i.images if im.modality == Modality.RGB), i.images[0] if i.images else None)
    return {"inspection_id": i.id, "mode": i.mode.value,
            "image": None if base is None else {"modality": base.modality.value, "width": base.width,
                                                "height": base.height, "url": file_url(base.original_path)},
            "panels": [{"id": p.id, "panel_code": p.panel_code, "grid_row": p.grid_row, "grid_col": p.grid_col,
                        "quad": (p.bbox_rgb_json or p.bbox_thermal_json or {}).get("quad"),
                        "predicted_class": p.predicted_class.value, "severity_level": p.severity_level.value,
                        "severity_score": p.severity_score} for p in sorted(i.panels, key=lambda p: (p.grid_row, p.grid_col))]}


@router.get("/inspections/{inspection_id}/priority")
def inspection_priority(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Ranked maintenance list; UNKNOWN panels are listed separately for manual inspection."""
    i = get_inspection(inspection_id, user, db)
    faulty = sorted((p for p in i.panels if p.priority_score > 0), key=lambda p: (-p.priority_score, p.panel_code))
    return {"inspection_id": i.id,
            "ranked": [{"rank": n, **panel_row(p)} for n, p in enumerate(faulty, 1)],
            "manual_inspection": [panel_row(p) for p in sorted(i.panels, key=lambda p: p.panel_code) if p.is_unknown]}


@router.delete("/inspections/{inspection_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_inspection(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> Response:
    i = get_inspection(inspection_id, user, db)
    if i.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
        raise HTTPException(status.HTTP_409_CONFLICT, "This inspection is still being analysed.")
    remove_files(i)
    db.delete(i)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/farms/{farm_id}/inspections")
def farm_inspections(farm_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    get_farm(farm_id, user, db)
    rows = db.scalars(select(Inspection).where(Inspection.farm_id == farm_id).order_by(Inspection.created_at.desc())).all()
    return [summary_out(i) for i in rows]
