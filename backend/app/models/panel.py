from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.enums import HealthClass, SeverityLevel, TaskStatus, Trend, str_enum


class Panel(Base):
    __tablename__ = "panels"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(
        ForeignKey("inspections.id", ondelete="CASCADE"), index=True
    )
    panel_code: Mapped[str] = mapped_column(String(20))  # e.g. "P07"
    grid_row: Mapped[int] = mapped_column(Integer)
    grid_col: Mapped[int] = mapped_column(Integer)

    # Detection geometry (rotated boxes) and image crops
    bbox_rgb_json: Mapped[dict | None] = mapped_column(JSON)
    bbox_thermal_json: Mapped[dict | None] = mapped_column(JSON)
    crop_rgb_path: Mapped[str | None] = mapped_column(String(500))
    crop_thermal_path: Mapped[str | None] = mapped_column(String(500))

    # Prediction
    predicted_class: Mapped[HealthClass] = mapped_column(str_enum(HealthClass))
    confidence: Mapped[float] = mapped_column(Float)
    is_unknown: Mapped[bool] = mapped_column(Boolean, default=False)
    probabilities_json: Mapped[dict | None] = mapped_column(JSON)

    # Severity
    severity_score: Mapped[float] = mapped_column(Float, default=0.0)
    severity_level: Mapped[SeverityLevel] = mapped_column(str_enum(SeverityLevel))
    delta_t: Mapped[float | None] = mapped_column(Float)
    affected_area: Mapped[float | None] = mapped_column(Float)  # 0-1
    affected_cells_json: Mapped[list | None] = mapped_column(JSON)  # ["R2C5", ...]

    # Explainability
    gradcam_rgb_path: Mapped[str | None] = mapped_column(String(500))
    gradcam_thermal_path: Mapped[str | None] = mapped_column(String(500))
    fusion_alpha_rgb: Mapped[float | None] = mapped_column(Float)
    fusion_alpha_thermal: Mapped[float | None] = mapped_column(Float)

    # Maintenance priority
    priority_score: Mapped[float] = mapped_column(Float, default=0.0)
    trend: Mapped[Trend | None] = mapped_column(str_enum(Trend))
    recommendation: Mapped[str | None] = mapped_column(Text)

    inspection: Mapped["Inspection"] = relationship(back_populates="panels")  # noqa: F821
    task: Mapped["MaintenanceTask | None"] = relationship(
        back_populates="panel", cascade="all, delete-orphan", uselist=False
    )
    feedback: Mapped[list["Feedback"]] = relationship(  # noqa: F821
        back_populates="panel", cascade="all, delete-orphan"
    )


class MaintenanceTask(Base):
    __tablename__ = "maintenance_tasks"

    id: Mapped[int] = mapped_column(primary_key=True)
    panel_id: Mapped[int] = mapped_column(
        ForeignKey("panels.id", ondelete="CASCADE"), unique=True
    )
    status: Mapped[TaskStatus] = mapped_column(str_enum(TaskStatus), default=TaskStatus.OPEN)
    assigned_to: Mapped[str | None] = mapped_column(String(100))
    notes: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    panel: Mapped["Panel"] = relationship(back_populates="task")
