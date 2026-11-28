"""Request bodies and small response models."""
import re

from pydantic import BaseModel, Field, field_validator

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=72)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not EMAIL_RE.match(v):
            raise ValueError("Enter a valid email address.")
        return v


class UserOut(BaseModel):
    id: int
    name: str
    email: str
    role: str


class UserUpdateIn(BaseModel):
    """Admin user management: change the role and / or enable or disable the account."""
    role: str | None = Field(default=None, pattern="^(user|admin)$")
    is_active: bool | None = None


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class FarmIn(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    location: str | None = Field(default=None, max_length=255)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    panel_type: int = 60

    @field_validator("panel_type")
    @classmethod
    def _cells(cls, v: int) -> int:
        if v not in (60, 72):
            raise ValueError("panel_type must be 60 or 72.")
        return v


class TaskIn(BaseModel):
    status: str | None = None                      # open | scheduled | resolved
    assigned_to: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=2000)


class FeedbackIn(BaseModel):
    corrected_class: str | None = None             # normal | soiled | physical_damage | hotspot | shading
    not_a_panel: bool = False
    comment: str | None = Field(default=None, max_length=2000)


class ReviewIn(BaseModel):
    status: str                                    # approved | rejected
