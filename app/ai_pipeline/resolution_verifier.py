from pathlib import Path
from typing import Any, Dict

from app.ai_pipeline.model_registry import model_registry
from app.ai_pipeline.vision_yolo import analyze_image
from app.core.constants import VerificationStatus


def verify_resolution_image(
    original_category: str | None,
    resolution_image_path: Path,
) -> Dict[str, Any]:
    """
    Before/After AI verification: re-run YOLO on the staff's resolution proof photo.
    If the original issue class is no longer detected, mark ai_verified.
    """
    if model_registry.get_yolo() is None:
        return {
            "status": VerificationStatus.MANUAL_REVIEW.value,
            "engine": model_registry.yolo_engine,
            "original_category": original_category,
            "issue_still_detected": None,
            "remaining_detections": [],
            "annotated_rel_path": None,
            "reason": "YOLO model unavailable; flagged for manual admin verification.",
        }

    result = analyze_image(resolution_image_path)
    target = (original_category or "").lower()
    still_found = [
        d
        for d in result.get("detections", [])
        if d.get("class_name", "").lower() == target and float(d.get("confidence", 0)) >= 0.35
    ]

    if still_found:
        return {
            "status": VerificationStatus.MANUAL_REVIEW.value,
            "engine": result["engine"],
            "original_category": original_category,
            "issue_still_detected": True,
            "remaining_detections": still_found,
            "annotated_rel_path": result.get("annotated_rel_path"),
            "reason": f"'{original_category}' still appears in the uploaded proof photo.",
        }

    return {
        "status": VerificationStatus.AI_VERIFIED.value,
        "engine": result["engine"],
        "original_category": original_category,
        "issue_still_detected": False,
        "remaining_detections": [],
        "annotated_rel_path": result.get("annotated_rel_path"),
        "reason": f"No '{original_category}' detected in the resolution photo.",
    }
