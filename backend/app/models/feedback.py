from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.enums import FeedbackStatus, HealthClass, str_enum


class Feedback(Base):
    """A user's correction of a panel prediction. The original prediction is never overwritten."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    panel_id: Mapped[int] = mapped_column(ForeignKey("panels.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    predicted_class: Mapped[HealthClass] = mapped_column(str_enum(HealthClass))
    corrected_class: Mapped[HealthClass | None] = mapped_column(str_enum(HealthClass))
    not_a_panel: Mapped[bool] = mapped_column(default=False)
    comment: Mapped[str | None] = mapped_column(Text)
    status: Mapped[FeedbackStatus] = mapped_column(
        str_enum(FeedbackStatus), default=FeedbackStatus.PENDING
    )
    reviewed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    panel: Mapped["Panel"] = relationship(back_populates="feedback")  # noqa: F821
