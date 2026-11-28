"""Enumerations shared by the ORM models (stored as strings in PostgreSQL)."""
import enum

from sqlalchemy import Enum as SAEnum


def str_enum(enum_cls: type[enum.Enum]) -> SAEnum:
    """Store an Enum as a VARCHAR with a CHECK constraint, using its values."""
    return SAEnum(
        enum_cls,
        native_enum=False,
        length=20,
        values_callable=lambda e: [m.value for m in e],
        validate_strings=True,
    )


class UserRole(str, enum.Enum):
    USER = "user"
    ADMIN = "admin"


class InspectionMode(str, enum.Enum):
    RGB = "rgb"
    THERMAL = "thermal"
    FUSION = "fusion"


class Modality(str, enum.Enum):
    RGB = "rgb"
    THERMAL = "thermal"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class HealthClass(str, enum.Enum):
    NORMAL = "normal"
    SOILED = "soiled"
    PHYSICAL_DAMAGE = "physical_damage"
    HOTSPOT = "hotspot"
    SHADING = "shading"
    UNKNOWN = "unknown"


class SeverityLevel(str, enum.Enum):
    HEALTHY = "healthy"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class Trend(str, enum.Enum):
    NEW = "new"
    WORSE = "worse"
    BETTER = "better"
    SAME = "same"


class TaskStatus(str, enum.Enum):
    OPEN = "open"
    SCHEDULED = "scheduled"
    RESOLVED = "resolved"


class FeedbackStatus(str, enum.Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ReportFormat(str, enum.Enum):
    PDF = "pdf"
    CSV = "csv"
    JSON = "json"
    ZIP = "zip"
