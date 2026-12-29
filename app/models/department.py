from sqlalchemy import Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    contact_email: Mapped[str] = mapped_column(String(150), nullable=False)
    default_sla_hours: Mapped[int] = mapped_column(Integer, default=48, nullable=False)

    users = relationship("User", back_populates="department")
    complaints = relationship("Complaint", back_populates="department")
