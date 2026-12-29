from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.constants import DUPLICATE_RADIUS_METERS, WorkflowStatus
from app.models.ai_analysis import AIAnalysis
from app.models.complaint import Complaint
from app.services.geo_service import bounding_box, haversine_meters


def cosine_similarity(vec_a: Optional[List[float]], vec_b: Optional[List[float]]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def find_duplicate_complaint(
    db: Session,
    complaint: Complaint,
    category: str,
    text_embedding: Optional[List[float]],
) -> Tuple[Optional[Complaint], Optional[float], Optional[float]]:
    """
    3-stage duplicate detection funnel:
      1. Spatial bounding box + recent time window + same category (in SQL)
      2. Exact Haversine distance filter (category-specific radius)
      3. Embedding cosine similarity check (or ultra-close <= 20m same category)

    Returns (parent_complaint, distance_meters, similarity_score).
    """
    if complaint.latitude is None or complaint.longitude is None:
        return None, None, None

    radius_m = DUPLICATE_RADIUS_METERS.get(category, 50.0)
    min_lat, max_lat, min_lon, max_lon = bounding_box(
        complaint.latitude, complaint.longitude, radius_m * 1.2
    )
    window_start = datetime.now(timezone.utc) - timedelta(days=settings.DUPLICATE_WINDOW_DAYS)

    inactive_statuses = [
        WorkflowStatus.REJECTED.value,
        WorkflowStatus.RESOLVED.value,
        WorkflowStatus.DUPLICATE_LINKED.value,
    ]

    candidates = (
        db.query(Complaint)
        .filter(
            Complaint.id != complaint.id,
            Complaint.parent_complaint_id.is_(None),
            Complaint.latitude.is_not(None),
            Complaint.longitude.is_not(None),
            Complaint.latitude.between(min_lat, max_lat),
            Complaint.longitude.between(min_lon, max_lon),
            Complaint.created_at >= window_start,
            Complaint.predicted_category == category,
            ~Complaint.workflow_status.in_(inactive_statuses),
        )
        .order_by(Complaint.created_at.asc())
        .all()
    )

    best_match: Optional[Complaint] = None
    best_dist: Optional[float] = None
    best_sim: float = -1.0

    for cand in candidates:
        dist = haversine_meters(
            complaint.latitude, complaint.longitude, cand.latitude, cand.longitude
        )
        if dist > radius_m:
            continue

        cand_analysis = (
            db.query(AIAnalysis).filter(AIAnalysis.complaint_id == cand.id).first()
        )
        cand_embedding = cand_analysis.text_embedding if cand_analysis else None
        sim = cosine_similarity(text_embedding, cand_embedding)

        # Match rule: strong semantic match OR very close same-category issue (e.g., image-only)
        is_semantic_match = sim >= settings.DUPLICATE_SIMILARITY_THRESHOLD
        is_proximal_match = dist <= 20.0

        if is_semantic_match or is_proximal_match:
            score_rank = sim if is_semantic_match else 0.70
            if score_rank > best_sim or (
                score_rank == best_sim and (best_dist is None or dist < best_dist)
            ):
                best_match = cand
                best_dist = dist
                best_sim = sim

    if not best_match:
        return None, None, None
    return best_match, round(best_dist or 0.0, 2), round(max(best_sim, 0.0), 3)
