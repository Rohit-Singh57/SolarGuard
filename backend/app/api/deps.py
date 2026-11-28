"""Shared FastAPI dependencies: current user and ownership checks."""
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import settings
from app.core.security import decode_access_token
from app.database import get_db
from app.models import Farm, Inspection, Panel, User
from app.models.enums import UserRole

oauth2 = OAuth2PasswordBearer(tokenUrl=f"{settings.api_prefix}/auth/login")


def current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    sub = decode_access_token(token)
    user = db.get(User, int(sub)) if sub and sub.isdigit() else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in or the session has expired.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not user.is_active:          # disabled by an admin: an old token stops working too
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "This account has been disabled. Contact an administrator.",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


def _allowed(user: User, owner_id: int) -> bool:
    return user.role == UserRole.ADMIN or user.id == owner_id


def get_farm(farm_id: int, user: User, db: Session) -> Farm:
    farm = db.get(Farm, farm_id)
    if farm is None or not _allowed(user, farm.owner_id):      # same answer either way: no id probing
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Farm not found.")
    return farm


def get_inspection(inspection_id: int, user: User, db: Session) -> Inspection:
    insp = db.get(Inspection, inspection_id)
    if insp is None or not _allowed(user, insp.farm.owner_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    return insp


def get_panel(panel_id: int, user: User, db: Session) -> Panel:
    panel = db.get(Panel, panel_id)
    if panel is None or not _allowed(user, panel.inspection.farm.owner_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Panel not found.")
    return panel
