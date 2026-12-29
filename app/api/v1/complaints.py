from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.ai_pipeline import orchestrator
from app.core.constants import (
    MediaType,
    ProcessingStatus,
    UserRole,
    WorkflowStatus,
)
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.complaint import Complaint
from app.models.complaint_media import ComplaintMedia
from app.models.user import User
from app.schemas.complaint import (
    ComplaintAcceptedResponse,
    ComplaintDetailResponse,
    ComplaintListResponse,
    ComplaintStatusResponse,
    MapPinResponse,
    ReopenRequest,
)
from app.services.complaint_service import (
    generate_tracking_code,
    log_status_change,
    serialize_detail,
    serialize_map_pin,
    serialize_summary,
)
from app.services.storage_service import storage_service

router = APIRouter(prefix="/complaints", tags=["Complaints"])


@router.post("", response_model=ComplaintAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_complaint(
    background_tasks: BackgroundTasks,
    description_text: Optional[str] = Form(None),
    latitude: Optional[float] = Form(None, ge=-90.0, le=90.0),
    longitude: Optional[float] = Form(None, ge=-180.0, le=180.0),
    image: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Accept a multimodal civic complaint (any combination of image, video, audio, text + GPS).
    Returns 202 Accepted immediately while the AI pipeline processes in the background.
    """
    clean_text = description_text.strip() if description_text else None
    has_image = image is not None and bool(image.filename)
    has_video = video is not None and bool(video.filename)
    has_audio = audio is not None and bool(audio.filename)

    if not any([clean_text, has_image, has_video, has_audio]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least one modality: image, video, audio, or text description.",
        )

    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both latitude and longitude must be provided together.",
        )

    complaint = Complaint(
        tracking_code=generate_tracking_code(db),
        user_id=current_user.id,
        description_text=clean_text,
        latitude=latitude,
        longitude=longitude,
        processing_status=ProcessingStatus.QUEUED.value,
        processing_stage="queued",
        workflow_status=WorkflowStatus.OPEN.value,
    )
    db.add(complaint)
    db.commit()
    db.refresh(complaint)

    # Save uploaded media files safely
    media_specs = [
        (image, MediaType.IMAGE.value) if has_image else None,
        (video, MediaType.VIDEO.value) if has_video else None,
        (audio, MediaType.AUDIO.value) if has_audio else None,
    ]
    for spec in media_specs:
        if not spec:
            continue
        upload_file, kind = spec
        rel_path, size_bytes, mime_type = await storage_service.save_upload(upload_file, kind)
        db.add(
            ComplaintMedia(
                complaint_id=complaint.id,
                media_type=kind,
                original_filename=upload_file.filename or f"{kind}_upload",
                file_path=rel_path,
                mime_type=mime_type,
                file_size_bytes=size_bytes,
            )
        )

    log_status_change(
        db,
        complaint.id,
        new_status=WorkflowStatus.OPEN.value,
        old_status=None,
        changed_by_user_id=current_user.id,
        remarks="Complaint submitted by citizen.",
    )
    db.commit()

    background_tasks.add_task(orchestrator.run_ai_pipeline, complaint.id)

    return ComplaintAcceptedResponse(
        id=complaint.id,
        tracking_code=complaint.tracking_code,
        processing_status=complaint.processing_status,
        processing_stage=complaint.processing_stage,
        message="Complaint accepted. AI multimodal analysis has started.",
    )


@router.get("/map", response_model=list[MapPinResponse])
def get_map_pins(
    category: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    db: Session = Depends(get_db),
):
    """Lightweight public Geo-pins for React Leaflet map & heatmap."""
    q = db.query(Complaint).filter(
        Complaint.latitude.is_not(None),
        Complaint.longitude.is_not(None),
        Complaint.parent_complaint_id.is_(None),
        Complaint.workflow_status != WorkflowStatus.REJECTED.value,
    )
    if category:
        q = q.filter(Complaint.final_category == category)
    if priority:
        q = q.filter(Complaint.priority == priority)
    if status_filter:
        q = q.filter(Complaint.workflow_status == status_filter)
    complaints = q.order_by(Complaint.created_at.desc()).limit(500).all()
    return [serialize_map_pin(c) for c in complaints]


@router.get("/mine", response_model=ComplaintListResponse)
def list_my_complaints(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    q = db.query(Complaint).filter(Complaint.user_id == current_user.id)
    total = q.count()
    items = (
        q.order_by(Complaint.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return ComplaintListResponse(
        items=[serialize_summary(c) for c in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/track/{tracking_code}", response_model=ComplaintDetailResponse)
def track_by_code(tracking_code: str, db: Session = Depends(get_db)):
    complaint = (
        db.query(Complaint)
        .filter(Complaint.tracking_code == tracking_code.strip().upper())
        .first()
    )
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    return serialize_detail(complaint)


@router.get("/{complaint_id}/status", response_model=ComplaintStatusResponse)
def get_complaint_status(
    complaint_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    if current_user.role == UserRole.CITIZEN.value and complaint.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    return ComplaintStatusResponse(
        id=complaint.id,
        tracking_code=complaint.tracking_code,
        processing_status=complaint.processing_status,
        processing_stage=complaint.processing_stage,
        workflow_status=complaint.workflow_status,
        predicted_category=complaint.predicted_category,
        final_category=complaint.final_category,
        severity_score=complaint.severity_score,
        priority=complaint.priority,
        report_count=complaint.report_count,
        parent_complaint_id=complaint.parent_complaint_id,
        score_breakdown=complaint.ai_analysis.score_breakdown if complaint.ai_analysis else None,
    )


@router.get("/{complaint_id}", response_model=ComplaintDetailResponse)
def get_complaint_detail(
    complaint_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    if current_user.role == UserRole.CITIZEN.value and complaint.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    return serialize_detail(complaint)


@router.post("/{complaint_id}/reopen", response_model=ComplaintDetailResponse)
def reopen_complaint(
    complaint_id: int,
    payload: ReopenRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
    if not complaint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Complaint not found")
    if complaint.user_id != current_user.id and current_user.role != UserRole.ADMIN.value:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    if complaint.workflow_status != WorkflowStatus.RESOLVED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only resolved complaints can be reopened.",
        )

    if complaint.resolved_at:
        resolved_ts = complaint.resolved_at
        if resolved_ts.tzinfo is None:
            resolved_ts = resolved_ts.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - resolved_ts > timedelta(days=7):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reopen window (7 days after resolution) has expired.",
            )

    old = complaint.workflow_status
    complaint.workflow_status = WorkflowStatus.REOPENED.value
    complaint.resolved_at = None
    log_status_change(
        db,
        complaint.id,
        new_status=WorkflowStatus.REOPENED.value,
        old_status=old,
        changed_by_user_id=current_user.id,
        remarks=payload.remarks,
    )
    db.commit()
    db.refresh(complaint)
    return serialize_detail(complaint)
