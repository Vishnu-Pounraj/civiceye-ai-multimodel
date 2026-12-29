from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class MediaItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    media_type: str
    original_filename: str
    file_url: str
    annotated_url: Optional[str] = None
    mime_type: str
    file_size_bytes: int
    duration_sec: Optional[float] = None
    created_at: datetime


class AIAnalysisResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    yolo_detections: Optional[list[dict[str, Any]]] = None
    frames_analyzed: int = 0
    vision_engine: Optional[str] = None
    detected_language: Optional[str] = None
    voice_transcript_raw: Optional[str] = None
    voice_transcript_en: Optional[str] = None
    speech_engine: Optional[str] = None
    nlp_keywords: Optional[list[str]] = None
    nlp_urgency_score: float = 0.0
    nlp_engine: Optional[str] = None
    modality_results: Optional[dict[str, Any]] = None
    fused_confidence: float = 0.0
    modality_conflict: bool = False
    score_breakdown: Optional[dict[str, Any]] = None
    resolution_verification: Optional[dict[str, Any]] = None
    ai_error: Optional[str] = None
    inference_time_ms: int = 0


class StatusHistoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    changed_by_user_id: Optional[int] = None
    old_status: Optional[str] = None
    new_status: str
    remarks: Optional[str] = None
    created_at: datetime


class ComplaintAcceptedResponse(BaseModel):
    id: int
    tracking_code: str
    processing_status: str
    processing_stage: str
    message: str


class ComplaintStatusResponse(BaseModel):
    id: int
    tracking_code: str
    processing_status: str
    processing_stage: str
    workflow_status: str
    predicted_category: Optional[str] = None
    final_category: Optional[str] = None
    severity_score: float
    priority: str
    report_count: int
    parent_complaint_id: Optional[int] = None
    score_breakdown: Optional[dict[str, Any]] = None


class ComplaintSummaryResponse(BaseModel):
    id: int
    tracking_code: str
    user_id: int
    department_id: Optional[int] = None
    department_name: Optional[str] = None
    assigned_staff_id: Optional[int] = None
    parent_complaint_id: Optional[int] = None
    description_text: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    address_text: Optional[str] = None
    ward: Optional[str] = None
    predicted_category: Optional[str] = None
    final_category: Optional[str] = None
    severity_score: float
    priority: str
    report_count: int
    processing_status: str
    processing_stage: str
    workflow_status: str
    verification_status: str
    sla_due_at: Optional[datetime] = None
    is_overdue: bool = False
    resolved_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class ComplaintDetailResponse(ComplaintSummaryResponse):
    media: list[MediaItemResponse] = Field(default_factory=list)
    ai_analysis: Optional[AIAnalysisResponse] = None
    history: list[StatusHistoryResponse] = Field(default_factory=list)


class ComplaintListResponse(BaseModel):
    items: list[ComplaintSummaryResponse]
    total: int
    page: int
    page_size: int


class MapPinResponse(BaseModel):
    id: int
    tracking_code: str
    latitude: float
    longitude: float
    category: Optional[str] = None
    priority: str
    severity_score: float
    workflow_status: str
    report_count: int
    address_text: Optional[str] = None


class ReopenRequest(BaseModel):
    remarks: str = Field(..., min_length=5, max_length=500)
