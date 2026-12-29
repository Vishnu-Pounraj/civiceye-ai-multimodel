from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.constants import UserRole
from app.core.database import get_db
from app.core.security import require_roles
from app.models.department import Department
from app.models.user import User
from app.schemas.department import DepartmentCreate, DepartmentResponse

router = APIRouter(prefix="/departments", tags=["Departments"])


@router.get("", response_model=list[DepartmentResponse])
def list_departments(db: Session = Depends(get_db)):
    return db.query(Department).order_by(Department.id.asc()).all()


@router.post("", response_model=DepartmentResponse, status_code=status.HTTP_201_CREATED)
def create_department(
    payload: DepartmentCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles([UserRole.ADMIN])),
):
    code = payload.code.strip().upper()
    if db.query(Department).filter(Department.code == code).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Department code '{code}' already exists",
        )
    dept = Department(
        name=payload.name.strip(),
        code=code,
        contact_email=str(payload.contact_email).lower(),
        default_sla_hours=payload.default_sla_hours,
    )
    db.add(dept)
    db.commit()
    db.refresh(dept)
    return dept
