"""SOLARGUARD FastAPI application entry point.

Run from the backend folder:
    uvicorn app.main:app --reload
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import admin, auth, farms, health, history, inspections, panels, reports, tasks
from app.config import settings

app = FastAPI(title=settings.app_name, version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for module in (health, auth, farms, inspections, panels, history, reports, tasks, admin):
    app.include_router(module.router, prefix=settings.api_prefix)

# Stored images (uploads, annotated images, crops, heatmaps). Each inspection folder has a
# random token in its name, so the links cannot be guessed; see services/inspection_runner.py.
settings.storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=settings.storage_dir), name="files")
