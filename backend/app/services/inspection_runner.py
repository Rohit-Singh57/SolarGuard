"""Runs the ML pipeline for one inspection (as a background job) and stores the results.

Files of an inspection live in  storage/inspections/<id>_<random token>/
    input/   the uploaded images
    out/     pipeline output: result.json, annotated images, crops, Grad-CAM overlays
Paths saved in the database are relative to the storage folder and are served under /files.
The random token makes the URLs unguessable (the files themselves are served without login,
so that <img> tags work).
"""
from __future__ import annotations

import logging
import shutil
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import ROOT_DIR, settings
from app.database import SessionLocal
from app.models import Inspection, MaintenanceTask, Panel
from app.models.enums import HealthClass, JobStatus, Modality, SeverityLevel, Trend

log = logging.getLogger("solarguard.runner")
_gpu = threading.Lock()          # one inspection on the GPU at a time
TREND_MARGIN = 2.0               # severity change smaller than this counts as "same"


def inspection_dir(insp: Inspection) -> Path | None:
    """storage/inspections/<id>_<token> (derived from the first image path)."""
    if not insp.images:
        return None
    return settings.storage_dir / Path(insp.images[0].original_path).parents[1]


def remove_files(insp: Inspection) -> None:
    d = inspection_dir(insp)
    if d and d.is_dir() and settings.storage_dir in d.parents:
        shutil.rmtree(d, ignore_errors=True)


def _previous(db: Session, insp: Inspection) -> dict[tuple[int, int], Panel]:
    """Panels of the previous finished inspection of the same farm and mode, by grid position."""
    prev = db.scalar(select(Inspection).where(
        Inspection.farm_id == insp.farm_id, Inspection.mode == insp.mode, Inspection.status == JobStatus.DONE,
        Inspection.id != insp.id, Inspection.created_at < insp.created_at)
        .order_by(Inspection.created_at.desc()).limit(1))
    return {(p.grid_row, p.grid_col): p for p in prev.panels} if prev else {}


def _history(item: dict, old: Panel | None, had_previous: bool, cfg: dict) -> tuple[Trend | None, float]:
    """Trend and final priority: pipeline priority (severity + spreading) + history bonuses."""
    faulty = not item["is_unknown"] and item["predicted_class"] != "normal"
    if not faulty or not had_previous:
        return (Trend.NEW if faulty and had_previous else None), item["priority_score"]
    was_faulty = old is not None and not old.is_unknown and old.predicted_class != HealthClass.NORMAL
    if not was_faulty:
        return Trend.NEW, item["priority_score"]
    score = item["priority_score"] + cfg["persistent_bonus"]
    diff = item["severity_score"] - old.severity_score
    if diff > TREND_MARGIN:
        return Trend.WORSE, min(score + cfg["worsening_bonus"], 100.0)
    return (Trend.BETTER if diff < -TREND_MARGIN else Trend.SAME), min(score, 100.0)


def run_job(inspection_id: int) -> None:
    """Background task. Never raises: failures are stored on the inspection."""
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))          # so that "ml.pipeline" can be imported
    db = SessionLocal()
    try:
        insp = db.get(Inspection, inspection_id)
        if insp is None:
            return
        base = inspection_dir(insp)
        paths = {im.modality.value: settings.storage_dir / im.original_path for im in insp.images}
        rel = base.relative_to(settings.storage_dir).as_posix()

        def progress(stage: str, pct: int) -> None:
            insp.stage, insp.progress = stage, pct
            db.commit()

        insp.status = JobStatus.PROCESSING
        progress("waiting for GPU", 1)
        with _gpu:
            from ml.pipeline.preprocess import load_config
            from ml.pipeline.run_pipeline import run_inspection
            res = run_inspection(insp.mode.value, paths.get("rgb"), paths.get("thermal"), base / "out", progress)

        for im in insp.images:
            v = res["validation"].get(im.modality.value)
            if v:
                im.validation_json, im.width, im.height = v, v.get("width"), v.get("height")
        if res["status"] != "done":
            insp.status, insp.error_msg, insp.stage = JobStatus.FAILED, res["message"], "rejected"
            insp.completed_at = datetime.now(timezone.utc)
            db.commit()
            return

        for im in insp.images:
            im.annotated_path = f"{rel}/out/{res['annotated'][im.modality.value]}"
        old = _previous(db, insp)
        cfg = load_config()["priority"]

        def stored(p: str | None) -> str | None:
            return f"{rel}/out/{p}" if p else None

        for item in res["panels"]:
            trend, priority = _history(item, old.get((item["grid_row"], item["grid_col"])), bool(old), cfg)
            panel = Panel(
                inspection_id=insp.id, panel_code=item["panel_code"], grid_row=item["grid_row"], grid_col=item["grid_col"],
                bbox_rgb_json=item["bbox_rgb_json"], bbox_thermal_json=item["bbox_thermal_json"],
                crop_rgb_path=stored(item["crop_rgb_path"]), crop_thermal_path=stored(item["crop_thermal_path"]),
                predicted_class=HealthClass(item["predicted_class"]), confidence=item["confidence"],
                is_unknown=item["is_unknown"],
                probabilities_json={**item["probabilities_json"], "_model_class": item["model_class"],
                                    "_unknown_reason": item["unknown_reason"], "_grid_estimated": item["grid_estimated"],
                                    "_thermal_contrast": item["thermal_contrast"], "_cell_grid": item["cell_grid"],
                                    "_cells_path": stored(item["cells_path"])},
                severity_score=item["severity_score"], severity_level=SeverityLevel(item["severity_level"]),
                delta_t=item["delta_t"], affected_area=item["affected_area"], affected_cells_json=item["affected_cells_json"],
                gradcam_rgb_path=stored(item["gradcam_rgb_path"]), gradcam_thermal_path=stored(item["gradcam_thermal_path"]),
                fusion_alpha_rgb=item["fusion_alpha_rgb"], fusion_alpha_thermal=item["fusion_alpha_thermal"],
                priority_score=priority, trend=trend, recommendation=item["recommendation"])
            if item["is_unknown"] or item["predicted_class"] != "normal":
                panel.task = MaintenanceTask()                 # status "open"
            db.add(panel)
        s = res["summary"]
        insp.total_panels, insp.healthy_count, insp.health_score = s["total_panels"], s["healthy_count"], s["health_score"]
        insp.model_version = res["model_version"][:50]
        insp.status, insp.stage, insp.progress = JobStatus.DONE, "done", 100
        insp.completed_at = datetime.now(timezone.utc)
        db.commit()
    except Exception:
        log.exception("inspection %s failed", inspection_id)
        db.rollback()
        insp = db.get(Inspection, inspection_id)
        if insp is not None:
            insp.status, insp.stage = JobStatus.FAILED, "error"
            insp.error_msg = "The analysis failed unexpectedly. Please try again."
            insp.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()
