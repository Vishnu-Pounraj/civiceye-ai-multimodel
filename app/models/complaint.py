from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import (
    PriorityLevel,
    ProcessingStatus,
    VerificationStatus,
    WorkflowStatus,
)
from app.core.database import Base


class Complaint(Base):
    __tablename__ = "complaints"
    __table_args__ = (
        Index("ix_complaints_geo_created", "latitude", "longitude", "created_at"),
        Index("ix_complaints_queue", "workflow_status", "priority", "created_at"),
        Index("ix_complaints_dept_status", "department_id", "workflow_status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    tracking_code: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    department_id: Mapped[int | None] = mapped_column(
        ForeignKey("departments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    assigned_staff_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    parent_complaint_id: Mapped[int | None] = mapped_column(
        ForeignKey("complaints.id", ondelete="SET NULL"), nullable=True, index=True
    )

    description_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Location
    latitude: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float(precision=53), nullable=True)
    address_text: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ward: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # AI & triage results
    predicted_category: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    final_category: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    severity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    priority: Mapped[str] = mapped_column(
        String(20), default=PriorityLevel.LOW.value, nullable=False, index=True
    )
    report_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    # Pipeline & workflow state
    processing_status: Mapped[str] = mapped_column(
        String(24), default=ProcessingStatus.QUEUED.value, nullable=False, index=True
    )
    processing_stage: Mapped[str] = mapped_column(
        String(64), default="queued", nullable=False
    )
    workflow_status: Mapped[str] = mapped_column(
        String(32), default=WorkflowStatus.OPEN.value, nullable=False, index=True
    )
    verification_status: Mapped[str] = mapped_column(
        String(24), default=VerificationStatus.PENDING.value, nullable=False
    )

    # SLA & timestamps
    sla_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Relationships
    reporter = relationship("User", back_populates="submitted_complaints", foreign_keys=[user_id])
    assigned_staff = relationship(
        "User", back_populates="assigned_complaints", foreign_keys=[assigned_staff_id]
    )
    department = relationship("Department", back_populates="complaints")
    parent_complaint = relationship(
        "Complaint", remote_side=[id], back_populates="duplicates"
    )
    duplicates = relationship("Complaint", back_populates="parent_complaint")
    media = relationship(
        "ComplaintMedia",
        back_populates="complaint",
        cascade="all, delete-orphan",
        order_by="ComplaintMedia.id",
    )
    ai_analysis = relationship(
        "AIAnalysis",
        back_populates="complaint",
        uselist=False,
        cascade="all, delete-orphan",
    )
    history = relationship(
        "StatusHistory",
        back_populates="complaint",
        cascade="all, delete-orphan",
        order_by="StatusHistory.created_at",
    )
