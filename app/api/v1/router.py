from fastapi import APIRouter

from app.api.v1 import (
    admin,
    analytics,
    auth,
    complaints,
    departments,
    notifications,
    staff,
)

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(departments.router)
api_router.include_router(complaints.router)
api_router.include_router(admin.router)
api_router.include_router(staff.router)
api_router.include_router(analytics.router)
api_router.include_router(notifications.router)
