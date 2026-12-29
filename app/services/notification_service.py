from typing import Optional

from sqlalchemy.orm import Session

from app.models.notification import Notification


def create_notification(
    db: Session,
    user_id: int,
    title: str,
    message: str,
    complaint_id: Optional[int] = None,
) -> Notification:
    note = Notification(
        user_id=user_id,
        complaint_id=complaint_id,
        title=title[:160],
        message=message,
        is_read=False,
    )
    db.add(note)
    return note
