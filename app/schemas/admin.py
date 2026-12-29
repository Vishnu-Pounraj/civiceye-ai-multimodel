from typing import Optional

from pydantic import BaseModel, Field

from app.core.constants import WorkflowStatus


class AssignComplaintRequest(BaseModel):
    department_id: Optional[int] = None
    assigned_staff_id: Optional[int] = None
    final_category: Optional[str] = None
    remarks: Optional[str] = Field(None, max_length=500)


class UpdateStatusRequest(BaseModel):
    workflow_status: WorkflowStatus
    remarks: Optional[str] = Field(None, max_length=500)


class StaffMemberResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str
    department_id: Optional[int] = None
    department_name: Optional[str] = None
