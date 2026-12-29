from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class AIAnalysis(Base):
    __tablename__ = "ai_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    complaint_id: Mapped[int] = mapped_column(
        ForeignKey("complaints.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )

    # Vision outputs
    yolo_detections: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    frames_analyzed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    vision_engine: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Voice STT outputs
    detected_language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    voice_transcript_raw: Mapped[str | None] = mapped_column(Text, nullable=True)
    voice_transcript_en: Mapped[str | None] = mapped_column(Text, nullable=True)
    speech_engine: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # NLP outputs
    nlp_keywords: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    nlp_urgency_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    text_embedding: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    nlp_engine: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Fusion & explainable severity
    modality_results: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    fused_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    modality_conflict: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    score_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Resolution verification
    resolution_verification: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Diagnostics
    ai_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    inference_time_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    complaint = relationship("Complaint", back_populates="ai_analysis")
