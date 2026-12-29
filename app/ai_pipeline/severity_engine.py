from typing import Any, Dict, Tuple

from app.core.constants import CATEGORY_BASE_RISK, PriorityLevel


def compute_severity_and_priority(
    category: str,
    fused_confidence: float,
    visual_area_ratio: float,
    detection_count: int,
    nlp_urgency_score: float,
    report_count: int = 1,
) -> Tuple[float, str, Dict[str, Any]]:
    """
    Explainable 0-100 severity scoring engine.

    Components:
      - base_category_risk     (0-20)
      - visual_severity        (0-30) : bbox area ratio + detection count
      - model_confidence_bonus (0-10) : fused confidence * 10
      - nlp_urgency_score      (0-25) : hazard keywords / urgency
      - duplicate_boost        (0-15) : min(15, (report_count - 1) * 5)
    """
    base_risk = float(CATEGORY_BASE_RISK.get(category, 8.0))

    area_component = min(20.0, visual_area_ratio * 60.0)
    count_component = min(10.0, detection_count * 3.0)
    visual_severity = round(min(30.0, area_component + count_component), 2)

    conf_bonus = round(min(10.0, max(0.0, fused_confidence) * 10.0), 2)
    urgency_pts = round(min(25.0, max(0.0, nlp_urgency_score) * 25.0), 2)
    dup_boost = round(min(15.0, max(0, report_count - 1) * 5.0), 2)

    total = round(
        min(100.0, base_risk + visual_severity + conf_bonus + urgency_pts + dup_boost),
        2,
    )

    if total >= 75.0:
        priority = PriorityLevel.CRITICAL.value
    elif total >= 55.0:
        priority = PriorityLevel.HIGH.value
    elif total >= 35.0:
        priority = PriorityLevel.MEDIUM.value
    else:
        priority = PriorityLevel.LOW.value

    breakdown = {
        "total_score": total,
        "priority": priority,
        "components": {
            "base_category_risk": {"score": base_risk, "max": 20},
            "visual_severity": {"score": visual_severity, "max": 30},
            "model_confidence_bonus": {"score": conf_bonus, "max": 10},
            "nlp_urgency_score": {"score": urgency_pts, "max": 25},
            "duplicate_boost": {"score": dup_boost, "max": 15},
        },
        "inputs": {
            "category": category,
            "visual_area_ratio": round(visual_area_ratio, 4),
            "detection_count": detection_count,
            "fused_confidence": round(fused_confidence, 4),
            "nlp_urgency_score": round(nlp_urgency_score, 4),
            "report_count": report_count,
        },
    }
    return total, priority, breakdown
