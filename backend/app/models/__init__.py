"""Import every model so SQLAlchemy and Alembic see all tables."""
from app.models.farm import Farm
from app.models.feedback import Feedback
from app.models.inspection import Image, Inspection
from app.models.panel import MaintenanceTask, Panel
from app.models.report import Report
from app.models.user import User

__all__ = ["User", "Farm", "Inspection", "Image", "Panel", "MaintenanceTask", "Feedback", "Report"]
