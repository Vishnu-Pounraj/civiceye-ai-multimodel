from collections import Counter
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.constants import UserRole, VerificationStatus, WorkflowStatus
from app.core.database import get_db
from app.core.security import require_roles
from app.models.complaint import Complaint
from app.schemas.analytics import (
    AnalyticsSummaryResponse,
    AnalyticsTrendsResponse,
    DailyCount,
)
from app.services.complaint_service import is_complaint_overdue

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/summary", response_model=AnalyticsSummaryResponse)
def get_summary(
    db: Session = Depends(get_db),
    _=Depends(require_roles([UserRole.ADMIN])),
):
    complaints = db.query(Complaint).all()
    total = len(complaints)
    open_count = sum(
        1
        for c in complaints
        if c.workflow_status
        in (
            WorkflowStatus.OPEN.value,
            WorkflowStatus.NEEDS_MANUAL_TRIAGE.value,
            WorkflowStatus.REOPENED.value,
        )
    )
    in_progress = sum(
        1
        for c in complaints
        if c.workflow_status
        in (
            WorkflowStatus.ASSIGNED.value,
            WorkflowStatus.IN_PROGRESS.value,
            WorkflowStatus.RESOLUTION_SUBMITTED.value,
        )
    )
    resolved = sum(1 for c in complaints if c.workflow_status == WorkflowStatus.RESOLVED.value)
    rejected = sum(1 for c in complaints if c.workflow_status == WorkflowStatus.REJECTED.value)
    overdue = sum(1 for c in complaints if is_complaint_overdue(c))
    duplicates = sum(1 for c in complaints if c.parent_complaint_id is not None)
    ai_verified = sum(
        1 for c in complaints if c.verification_status == VerificationStatus.AI_VERIFIED.value
    )

    durations = []
    for c in complaints:
        if c.resolved_at and c.created_at:
            r_ts = c.resolved_at if c.resolved_at.tzinfo else c.resolved_at.replace(tzinfo=timezone.utc)
            c_ts = c.created_at if c.created_at.tzinfo else c.created_at.replace(tzinfo=timezone.utc)
            durations.append(max(0.0, (r_ts - c_ts).total_seconds() / 3600.0))
    avg_hours = round(sum(durations) / len(durations), 2) if durations else 0.0

    return AnalyticsSummaryResponse(
        total_complaints=total,
        open_complaints=open_count,
        in_progress_complaints=in_progress,
        resolved_complaints=resolved,
        rejected_complaints=rejected,
        overdue_complaints=overdue,
        duplicates_merged=duplicates,
        ai_verified_resolutions=ai_verified,
        avg_resolution_hours=avg_hours,
    )


@router.get("/trends", response_model=AnalyticsTrendsResponse)
def get_trends(
    db: Session = Depends(get_db),
    _=Depends(require_roles([UserRole.ADMIN])),
):
    complaints = db.query(Complaint).all()
    by_cat = Counter((c.final_category or c.predicted_category or "unclassified") for c in complaints)
    by_prio = Counter(c.priority for c in complaints)
    by_status = Counter(c.workflow_status for c in complaints)
    by_dept = Counter(c.department.name if c.department else "Unassigned" for c in complaints)

    today = datetime.now(timezone.utc).date()
    day_keys = [(today - timedelta(days=i)).isoformat() for i in range(13, -1, -1)]
    day_counts = {k: 0 for k in day_keys}
    for c in complaints:
        if c.created_at:
            key = c.created_at.date().isoformat()
            if key in day_counts:
                day_counts[key] += 1

    return AnalyticsTrendsResponse(
        by_category=dict(by_cat),
        by_priority=dict(by_prio),
        by_status=dict(by_status),
        by_department=dict(by_dept),
        daily_volume_last_14_days=[DailyCount(date=k, count=v) for k, v in day_counts.items()],
    )
