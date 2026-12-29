from typing import Dict

from pydantic import BaseModel


class AnalyticsSummaryResponse(BaseModel):
    total_complaints: int
    open_complaints: int
    in_progress_complaints: int
    resolved_complaints: int
    rejected_complaints: int
    overdue_complaints: int
    duplicates_merged: int
    ai_verified_resolutions: int
    avg_resolution_hours: float


class DailyCount(BaseModel):
    date: str
    count: int


class AnalyticsTrendsResponse(BaseModel):
    by_category: Dict[str, int]
    by_priority: Dict[str, int]
    by_status: Dict[str, int]
    by_department: Dict[str, int]
    daily_volume_last_14_days: list[DailyCount]
