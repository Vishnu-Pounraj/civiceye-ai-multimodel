from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.constants import UserRole, VerificationStatus, WorkflowStatus
from app.core.database import get_db
from app.core.security import require_roles
from app.models.complaint import Complaint
from app.models.department import Department
from app.models.user import User
from app.schemas.admin import (
    AssignComplaintRequest,
    StaffMemberResponse,
    UpdateStatusRequest,
)
from app.schemas.complaint import ComplaintDetailResponse, ComplaintListResponse
from app.services.complaint_service import (
    log_status_change,
    serialize_detail,
    serialize_summary,
)
from app.services.notification_service import create_notification

router = APIRouter(prefix="/admin", tags=["Admin Dashboard"])


@router.get("/complaints", response_model=ComplaintListResponse)
def list_all_complaints(
    category: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    department_id: Optional[int] = Query(None),
    overdue: Optional[bool] = Query(None),
    search: Optional[str] = Query(None),
    sort_by: str = Query("severity_desc"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    _: User = Depends(require_roles([UserRole.ADMIN])),
):
    q = db.query(Complaint)
    if category:
        q = q.filter(Complaint.final_category == category)
    if priority:
        q = q.filter(Complaint.priority == priority)
    if status_filter:
        q = q.filter(Complaint.workflow_status == status_filter)
    if department_id:
        q = q.filter(Complaint.department_id == department_id)
    if overdue is True:
        now = datetime.now(timezone.utc)
        q = q.filter(
            Complaint.sla_due_at.is_not(None),
            Complaint.sla_due_at < now,
            ~Complaint.workflow_status.in_(
                [
                    WorkflowStatus.RESOLVED.value,
                    WorkflowStatus.REJECTED.value,
                    WorkflowStatus.DUPLICATE_LINKED.value,
                ]
            ),
        )
    if search:
        term = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Complaint.tracking_code.ilike(term),
                Complaint.description_text.ilike(term),
                Complaint.address_text.ilike(term),
                Complaint.ward.ilike(term),
            )
        )

    order_map = {
        "severity_desc": Complaint.severity_score.desc(),
        "created_desc": Complaint.created_at.desc(),
        "created_asc": Complaint.created_at.asc(),
        "reports_desc": Complaint.report_count.desc(),
        "sla_asc": Complaint.sla_due_at.asc(),
    }
    q = q.order_by(order_map.get(sort_by, Complaint.severity_score.desc()))

    total = q.count()
    items = q.offset((page - 1) * page_size).limit(page_size).all()
    return ComplaintListResponse(
        items=[serialize_summary(c) for c in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/staff", response_model=list[StaffMemberResponse])
def list_staff(
    department_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
    _: User = Depends(require_roles([UserRole.ADMIN])),
):
    q = db.query(User).filter(User.role == UserRole.STAFF.value)
    if department_id:
        q = q.filter(User.department_id == department_id)
    users = q.order_by(User.name.asc()).all()
    return [
        StaffMemberResponse(
            id=u.id,
            name=u.name,
            email=u.email,
            role=u.role,
            department_id=u.department_id,
            department_name=u.department.name if u.department else None,
        )
        for u in users
    ]


@router.patch("/complaints/{complaint_id}/assign", response_model=ComplaintDetailResponse)
def assign_complaint(
    complaint_id: int,
    payload: AssignComplaintRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles([UserRole.ADMIN])),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")

    if payload.department_id is not None:
        dept = db.query(Department).filter(Department.id == payload.department_id).first()
        if not dept:
            raise HTTPException(status_code=404, detail="Department not found")
        complaint.department_id = dept.id

    if payload.assigned_staff_id is not None:
        staff = (
            db.query(User)
            .filter(User.id == payload.assigned_staff_id, User.role == UserRole.STAFF.value)
            .first()
        )
        if not staff:
            raise HTTPException(status_code=404, detail="Staff member not found")
        complaint.assigned_staff_id = staff.id
        if not complaint.department_id and staff.department_id:
            complaint.department_id = staff.department_id
        create_notification(
            db,
            user_id=staff.id,
            complaint_id=complaint.id,
            title="New Task Assigned",
            message=f"You have been assigned complaint {complaint.tracking_code} ({complaint.priority.upper()}).",
        )

    if payload.final_category:
        complaint.final_category = payload.final_category.strip().lower()

    old_status = complaint.workflow_status
    complaint.workflow_status = WorkflowStatus.ASSIGNED.value
    log_status_change(
        db,
        complaint.id,
        new_status=WorkflowStatus.ASSIGNED.value,
        old_status=old_status,
        changed_by_user_id=admin.id,
        remarks=payload.remarks or "Assigned by administrator.",
    )
    create_notification(
        db,
        user_id=complaint.user_id,
        complaint_id=complaint.id,
        title="Complaint Assigned",
        message=f"Your complaint {complaint.tracking_code} has been assigned to the maintenance team.",
    )
    db.commit()
    db.refresh(complaint)
    return serialize_detail(complaint)


@router.patch("/complaints/{complaint_id}/status", response_model=ComplaintDetailResponse)
def update_complaint_status(
    complaint_id: int,
    payload: UpdateStatusRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles([UserRole.ADMIN])),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")

    old_status = complaint.workflow_status
    new_status = payload.workflow_status.value
    complaint.workflow_status = new_status

    if new_status == WorkflowStatus.RESOLVED.value:
        complaint.resolved_at = datetime.now(timezone.utc)
        if complaint.verification_status == VerificationStatus.PENDING.value:
            complaint.verification_status = VerificationStatus.MANUAL_REVIEW.value
        # Also resolve linked duplicate reports cleanly
        for dup in complaint.duplicates:
            if dup.workflow_status != WorkflowStatus.RESOLVED.value:
                dup.workflow_status = WorkflowStatus.RESOLVED.value
                dup.resolved_at = complaint.resolved_at
                create_notification(
                    db,
                    user_id=dup.user_id,
                    complaint_id=dup.id,
                    title="Linked Issue Resolved",
                    message=f"The parent issue {complaint.tracking_code} linked to your report {dup.tracking_code} is resolved.",
                )

    log_status_change(
        db,
        complaint.id,
        new_status=new_status,
        old_status=old_status,
        changed_by_user_id=admin.id,
        remarks=payload.remarks or f"Status updated to {new_status} by admin.",
    )
    create_notification(
        db,
        user_id=complaint.user_id,
        complaint_id=complaint.id,
        title="Complaint Status Updated",
        message=f"Complaint {complaint.tracking_code} is now '{new_status}'.",
    )
    db.commit()
    db.refresh(complaint)
    return serialize_detail(complaint)
