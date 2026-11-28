"""Downloadable reports of an inspection (PDF, CSV, JSON, ZIP) and model information."""
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_inspection
from app.api.history import compare
from app.config import ROOT_DIR, settings
from app.database import get_db
from app.models import Inspection, Report, User
from app.models.enums import JobStatus, ReportFormat
from app.services import report_builder as rb
from app.services.inspection_runner import inspection_dir

router = APIRouter(tags=["reports"])
MEDIA = {"pdf": "application/pdf", "csv": "text/csv", "json": "application/json", "zip": "application/zip"}


def report_out(r: Report) -> dict:
    return {"id": r.id, "inspection_id": r.inspection_id, "format": r.format.value, "created_at": r.created_at,
            "download_url": f"{settings.api_prefix}/reports/{r.id}/download"}


@router.post("/inspections/{inspection_id}/reports", status_code=status.HTTP_201_CREATED)
def create_report(inspection_id: int, format: ReportFormat = ReportFormat.PDF,
                  user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    insp = get_inspection(inspection_id, user, db)
    if insp.status != JobStatus.DONE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Reports are available once the inspection has finished.")
    comparison = None
    if format in (ReportFormat.PDF, ReportFormat.ZIP):
        prev = db.scalar(select(Inspection).where(
            Inspection.farm_id == insp.farm_id, Inspection.status == JobStatus.DONE, Inspection.mode == insp.mode,
            Inspection.created_at < insp.created_at).order_by(Inspection.created_at.desc()).limit(1))
        comparison = compare(prev, insp) if prev else None
    if format == ReportFormat.CSV:
        data = rb.build_csv(insp)
    elif format == ReportFormat.JSON:
        data = rb.build_json(insp)
    else:
        pdf = rb.build_pdf(insp, comparison, user.name)
        data = pdf if format == ReportFormat.PDF else rb.build_zip(insp, pdf, rb.build_csv(insp), rb.build_json(insp))
    folder = inspection_dir(insp) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    report = Report(inspection_id=insp.id, format=format, file_path="")
    db.add(report)
    db.flush()
    path = folder / f"SG-{insp.id:05d}_{report.id}.{format.value}"
    path.write_bytes(data)
    report.file_path = path.relative_to(settings.storage_dir).as_posix()
    db.commit()
    return report_out(report)


@router.get("/inspections/{inspection_id}/reports")
def list_reports(inspection_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    insp = get_inspection(inspection_id, user, db)
    return [report_out(r) for r in sorted(insp.reports, key=lambda r: r.created_at, reverse=True)]


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> FileResponse:
    r = db.get(Report, report_id)
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found.")
    get_inspection(r.inspection_id, user, db)                      # ownership check
    path = settings.storage_dir / r.file_path
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The report file is no longer available.")
    return FileResponse(path, media_type=MEDIA[r.format.value],
                        filename=f"solarguard_SG-{r.inspection_id:05d}.{r.format.value}")


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


@router.get("/models/metrics")
def model_metrics(user: User = Depends(current_user)) -> dict:
    """Which models the pipeline uses and their stored evaluation results (About / Models page)."""
    import yaml
    cfg = yaml.safe_load((ROOT_DIR / "ml" / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    w, base = cfg["weights"], settings.weights_dir
    eval_ = _read(base / "pipeline_eval" / "pipeline_eval.json") or {}
    whole = {m: {k: eval_[m][k] for k in ("accuracy_pct", "macro_f1", "recall_pct", "n", "unknown_check")}
             for m in ("rgb", "thermal", "fusion", "fusion_rgb", "fusion_thermal") if m in eval_}
    return {
        "classes": ["normal", "soiled", "physical_damage", "hotspot", "shading"],
        "in_use": w,
        "classifiers": {m: _read(base / w[m] / "test_metrics.json") for m in ("rgb", "thermal")},
        "detectors": {m: _read(base / f"det_{m}" / "test_metrics.json") for m in ("rgb", "thermal")},
        "whole_scene_test": {"splits": eval_.get("splits"), "models": whole,
                             "note": "Panels found and cropped by the pipeline on DM-PV test scenes."},
        "fusion_stored_crop_comparison": _read(base / "fusion_comparison.json"),
        "severity": cfg["severity"], "priority": cfg["priority"],
        "limitations": [
            "All whole-scene results come from one dataset (DM-PV).",
            "Fusion needs RGB and thermal images of the same frame.",
            "Thermal severity uses image contrast, not measured temperature.",
            "The thermal panel detector was trained on one flight and may miss panels elsewhere.",
        ],
    }
