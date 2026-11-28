"""Farms: list, create, read, update, delete (each user sees only their own farms)."""
from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, get_farm
from app.database import get_db
from app.models import Farm, Inspection, User
from app.models.enums import JobStatus
from app.schemas.common import FarmIn

router = APIRouter(prefix="/farms", tags=["farms"])


def farm_out(f: Farm, db: Session) -> dict:
    last = db.scalar(select(Inspection).where(Inspection.farm_id == f.id, Inspection.status == JobStatus.DONE)
                     .order_by(Inspection.created_at.desc()).limit(1))
    return {"id": f.id, "name": f.name, "location": f.location, "latitude": f.latitude, "longitude": f.longitude,
            "panel_type": f.panel_type, "created_at": f.created_at,
            "inspection_count": len(f.inspections),
            "last_inspection": None if last is None else {
                "id": last.id, "mode": last.mode.value, "created_at": last.created_at,
                "health_score": last.health_score, "total_panels": last.total_panels}}


@router.get("")
def list_farms(user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    farms = db.scalars(select(Farm).where(Farm.owner_id == user.id).order_by(Farm.created_at.desc())).all()
    return [farm_out(f, db) for f in farms]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_farm(body: FarmIn, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    farm = Farm(owner_id=user.id, **body.model_dump())
    db.add(farm)
    db.commit()
    return farm_out(farm, db)


@router.get("/{farm_id}")
def read_farm(farm_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return farm_out(get_farm(farm_id, user, db), db)


@router.put("/{farm_id}")
def update_farm(farm_id: int, body: FarmIn, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    farm = get_farm(farm_id, user, db)
    for k, v in body.model_dump().items():
        setattr(farm, k, v)
    db.commit()
    return farm_out(farm, db)


@router.delete("/{farm_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_farm(farm_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> Response:
    """Deletes the farm with all its inspections and their stored files."""
    from app.services.inspection_runner import remove_files
    farm = get_farm(farm_id, user, db)
    for insp in farm.inspections:
        remove_files(insp)
    db.delete(farm)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
