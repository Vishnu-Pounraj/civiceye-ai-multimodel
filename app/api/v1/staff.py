from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.ai_pipeline.resolution_verifier import verify_resolution_image
from app.core.constants import (
    MediaType,
    UserRole,
    VerificationStatus,
    WorkflowStatus,
)
from app.core.database import get_db
from app.core.security import require_roles
from app.models.ai_analysis import AIAnalysis
from app.models.complaint import Complaint
from app.models.complaint_media import ComplaintMedia
from app.models.user import User
from app.schemas.complaint import ComplaintDetailResponse, ComplaintSummaryResponse
from app.services.complaint_service import (
    log_status_change,
    serialize_detail,
    serialize_summary,
)
from app.services.notification_service import create_notification
from app.services.storage_service import storage_service

router = APIRouter(prefix="/staff", tags=["Field Staff"])


@router.get("/tasks", response_model=list[ComplaintSummaryResponse])
def list_my_tasks(
    db: Session = Depends(get_db),
    staff: User = Depends(require_roles([UserRole.STAFF, UserRole.ADMIN])),
):
    q = db.query(Complaint)
    if staff.role == UserRole.STAFF.value:
        q = q.filter(Complaint.assigned_staff_id == staff.id)
    tasks = (
        q.filter(
            Complaint.workflow_status.in_(
                [
                    WorkflowStatus.ASSIGNED.value,
                    WorkflowStatus.IN_PROGRESS.value,
                    WorkflowStatus.REOPENED.value,
                    WorkflowStatus.RESOLUTION_SUBMITTED.value,
                ]
            )
        )
        .order_by(Complaint.sla_due_at.asc(), Complaint.severity_score.desc())
        .all()
    )
    return [serialize_summary(t) for t in tasks]


@router.post("/tasks/{complaint_id}/start", response_model=ComplaintDetailResponse)
def start_task(
    complaint_id: int,
    db: Session = Depends(get_db),
    staff: User = Depends(require_roles([UserRole.STAFF, UserRole.ADMIN])),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if staff.role == UserRole.STAFF.value and complaint.assigned_staff_id != staff.id:
        raise HTTPException(status_code=403, detail="Task is not assigned to you")

    old = complaint.workflow_status
    complaint.workflow_status = WorkflowStatus.IN_PROGRESS.value
    log_status_change(
        db,
        complaint.id,
        new_status=WorkflowStatus.IN_PROGRESS.value,
        old_status=old,
        changed_by_user_id=staff.id,
        remarks="Field staff started work.",
    )
    db.commit()
    db.refresh(complaint)
    return serialize_detail(complaint)


@router.post("/tasks/{complaint_id}/resolve", response_model=ComplaintDetailResponse)
async def submit_resolution(
    complaint_id: int,
    remarks: str = Form("Issue resolved by field team."),
    proof_image: UploadFile = File(...),
    db: Session = Depends(get_db),
    staff: User = Depends(require_roles([UserRole.STAFF, UserRole.ADMIN])),
):
    """Upload resolution proof photo and trigger YOLO before/after verification."""
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if staff.role == UserRole.STAFF.value and complaint.assigned_staff_id != staff.id:
        raise HTTPException(status_code=403, detail="Task is not assigned to you")

    rel_path, size_bytes, mime_type = await storage_service.save_upload(
        proof_image, MediaType.RESOLUTION_IMAGE.value
    )
    media = ComplaintMedia(
        complaint_id=complaint.id,
        media_type=MediaType.RESOLUTION_IMAGE.value,
        original_filename=proof_image.filename or "resolution.jpg",
        file_path=rel_path,
        mime_type=mime_type,
        file_size_bytes=size_bytes,
    )
    db.add(media)

    target_cat = complaint.final_category or complaint.predicted_category
    verification = verify_resolution_image(target_cat, storage_service.abs_path(rel_path))
    if verification.get("annotated_rel_path"):
        media.annotated_path = verification["annotated_rel_path"]

    analysis = db.query(AIAnalysis).filter(AIAnalysis.complaint_id == complaint.id).first()
    if not analysis:
        analysis = AIAnalysis(complaint_id=complaint.id)
        db.add(analysis)
    analysis.resolution_verification = verification

    old_status = complaint.workflow_status
    complaint.verification_status = verification["status"]
    if verification["status"] == VerificationStatus.AI_VERIFIED.value:
        complaint.workflow_status = WorkflowStatus.RESOLVED.value
        complaint.resolved_at = datetime.now(timezone.utc)
        for dup in complaint.duplicates:
            dup.workflow_status = WorkflowStatus.RESOLVED.value
            dup.resolved_at = complaint.resolved_at
            create_notification(
                db,
                user_id=dup.user_id,
                complaint_id=dup.id,
                title="Linked Issue Resolved (AI Verified)",
                message=f"Issue {complaint.tracking_code} linked to your report is now verified resolved.",
            )
        create_notification(
            db,
            user_id=complaint.user_id,
            complaint_id=complaint.id,
            title="Issue Resolved & AI Verified",
            message=f"Your complaint {complaint.tracking_code} has been fixed and verified.",
        )
    else:
        complaint.workflow_status = WorkflowStatus.RESOLUTION_SUBMITTED.value

    log_status_change(
        db,
        complaint.id,
        new_status=complaint.workflow_status,
        old_status=old_status,
        changed_by_user_id=staff.id,
        remarks=f"{remarks} | Verification: {verification['reason']}",
    )
    db.commit()
    db.refresh(complaint)
    return serialize_detail(complaint)
