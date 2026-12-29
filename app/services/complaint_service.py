import secrets
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.core.constants import WorkflowStatus
from app.models.complaint import Complaint
from app.models.status_history import StatusHistory
from app.schemas.complaint import (
    AIAnalysisResponse,
    ComplaintDetailResponse,
    ComplaintSummaryResponse,
    MapPinResponse,
    MediaItemResponse,
    StatusHistoryResponse,
)
from app.services.storage_service import storage_service


def generate_tracking_code(db: Session) -> str:
    """Generate a human-friendly unique tracking code like CE-2026-0001."""
    year = datetime.now(timezone.utc).year
    prefix = f"CE-{year}-"
    count = db.query(Complaint).count()
    for offset in range(1, 25):
        candidate = f"{prefix}{count + offset:04d}"
        exists = (
            db.query(Complaint.id)
            .filter(Complaint.tracking_code == candidate)
            .first()
        )
        if not exists:
            return candidate
    return f"{prefix}{secrets.token_hex(3).upper()}"


def log_status_change(
    db: Session,
    complaint_id: int,
    new_status: str,
    old_status: Optional[str] = None,
    changed_by_user_id: Optional[int] = None,
    remarks: Optional[str] = None,
) -> StatusHistory:
    entry = StatusHistory(
        complaint_id=complaint_id,
        changed_by_user_id=changed_by_user_id,
        old_status=old_status,
        new_status=new_status,
        remarks=remarks,
    )
    db.add(entry)
    return entry


def is_complaint_overdue(complaint: Complaint) -> bool:
    if not complaint.sla_due_at:
        return False
    if complaint.workflow_status in (
        WorkflowStatus.RESOLVED.value,
        WorkflowStatus.REJECTED.value,
        WorkflowStatus.DUPLICATE_LINKED.value,
    ):
        return False
    due = complaint.sla_due_at
    if due.tzinfo is None:
        due = due.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) > due


def serialize_summary(complaint: Complaint) -> ComplaintSummaryResponse:
    return ComplaintSummaryResponse(
        id=complaint.id,
        tracking_code=complaint.tracking_code,
        user_id=complaint.user_id,
        department_id=complaint.department_id,
        department_name=complaint.department.name if complaint.department else None,
        assigned_staff_id=complaint.assigned_staff_id,
        parent_complaint_id=complaint.parent_complaint_id,
        description_text=complaint.description_text,
        latitude=complaint.latitude,
        longitude=complaint.longitude,
        address_text=complaint.address_text,
        ward=complaint.ward,
        predicted_category=complaint.predicted_category,
        final_category=complaint.final_category,
        severity_score=complaint.severity_score,
        priority=complaint.priority,
        report_count=complaint.report_count,
        processing_status=complaint.processing_status,
        processing_stage=complaint.processing_stage,
        workflow_status=complaint.workflow_status,
        verification_status=complaint.verification_status,
        sla_due_at=complaint.sla_due_at,
        is_overdue=is_complaint_overdue(complaint),
        resolved_at=complaint.resolved_at,
        created_at=complaint.created_at,
        updated_at=complaint.updated_at,
    )


def serialize_detail(complaint: Complaint) -> ComplaintDetailResponse:
    base = serialize_summary(complaint)
    media_items = [
        MediaItemResponse(
            id=m.id,
            media_type=m.media_type,
            original_filename=m.original_filename,
            file_url=storage_service.to_url(m.file_path) or "",
            annotated_url=storage_service.to_url(m.annotated_path),
            mime_type=m.mime_type,
            file_size_bytes=m.file_size_bytes,
            duration_sec=m.duration_sec,
            created_at=m.created_at,
        )
        for m in complaint.media
    ]
    analysis = (
        AIAnalysisResponse.model_validate(complaint.ai_analysis)
        if complaint.ai_analysis
        else None
    )
    history = [StatusHistoryResponse.model_validate(h) for h in complaint.history]
    return ComplaintDetailResponse(
        **base.model_dump(),
        media=media_items,
        ai_analysis=analysis,
        history=history,
    )


def serialize_map_pin(complaint: Complaint) -> MapPinResponse:
    return MapPinResponse(
        id=complaint.id,
        tracking_code=complaint.tracking_code,
        latitude=complaint.latitude,
        longitude=complaint.longitude,
        category=complaint.final_category or complaint.predicted_category,
        priority=complaint.priority,
        severity_score=complaint.severity_score,
        workflow_status=complaint.workflow_status,
        report_count=complaint.report_count,
        address_text=complaint.address_text,
    )
