"""Idempotent seed data for departments and demo accounts."""

from sqlalchemy.orm import Session

from app.core.constants import DEFAULT_DEPARTMENTS, UserRole
from app.core.security import hash_password
from app.models.department import Department
from app.models.user import User


def seed_departments(db: Session) -> dict[str, Department]:
    depts: dict[str, Department] = {}
    for spec in DEFAULT_DEPARTMENTS:
        existing = db.query(Department).filter(Department.code == spec["code"]).first()
        if not existing:
            existing = Department(**spec)
            db.add(existing)
            db.flush()
        depts[str(spec["code"])] = existing
    db.commit()
    return depts


def seed_demo_users(db: Session, depts: dict[str, Department]) -> None:
    demo_users = [
        {
            "name": "Admin",
            "email": "admin@civiceye.ai",
            "password": "Admin@123",
            "role": UserRole.ADMIN.value,
            "department_id": None,
        },
        {
            "name": "Roads Field Officer",
            "email": "roads.staff@civiceye.ai",
            "password": "Staff@123",
            "role": UserRole.STAFF.value,
            "department_id": depts["ROADS"].id if "ROADS" in depts else None,
        },
        {
            "name": "Sanitation Field Officer",
            "email": "sanitation.staff@civiceye.ai",
            "password": "Staff@123",
            "role": UserRole.STAFF.value,
            "department_id": depts["SANITATION"].id if "SANITATION" in depts else None,
        },
        {
            "name": "Water Supply Officer",
            "email": "water.staff@civiceye.ai",
            "password": "Staff@123",
            "role": UserRole.STAFF.value,
            "department_id": depts["WATER"].id if "WATER" in depts else None,
        },
        {
            "name": "Drainage Field Officer",
            "email": "drainage.staff@civiceye.ai",
            "password": "Staff@123",
            "role": UserRole.STAFF.value,
            "department_id": depts["DRAINAGE"].id if "DRAINAGE" in depts else None,
        },
        {
            "name": "Demo Citizen",
            "email": "citizen@civiceye.ai",
            "password": "Citizen@123",
            "role": UserRole.CITIZEN.value,
            "department_id": None,
        },
    ]

    for spec in demo_users:
        if db.query(User).filter(User.email == spec["email"]).first():
            continue
        db.add(
            User(
                name=spec["name"],
                email=spec["email"],
                password_hash=hash_password(spec["password"]),
                role=spec["role"],
                department_id=spec["department_id"],
            )
        )
    db.commit()
