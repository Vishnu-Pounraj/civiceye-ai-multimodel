from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.core.constants import (
    CATEGORY_TO_DEPT_CODE,
    SLA_HOURS_BY_PRIORITY,
    PriorityLevel,
)
from app.models.department import Department


def resolve_department(db: Session, category: Optional[str]) -> Optional[Department]:
    """Map predicted/final civic category to the responsible Department row."""
    code = CATEGORY_TO_DEPT_CODE.get(category or "other", "GENERAL")
    dept = db.query(Department).filter(Department.code == code).first()
    if not dept:
        dept = db.query(Department).filter(Department.code == "GENERAL").first()
    return dept


def calculate_sla_due_at(
    priority: str,
    created_at: Optional[datetime] = None,
) -> datetime:
    """Compute target SLA deadline timestamp from priority tier."""
    base_time = created_at or datetime.now(timezone.utc)
    if base_time.tzinfo is None:
        base_time = base_time.replace(tzinfo=timezone.utc)
    try:
        tier = PriorityLevel(priority)
    except ValueError:
        tier = PriorityLevel.MEDIUM
    hours = SLA_HOURS_BY_PRIORITY.get(tier, 120)
    return base_time + timedelta(hours=hours)
