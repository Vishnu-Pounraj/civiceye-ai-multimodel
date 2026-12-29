from collections import defaultdict
from typing import Any, Dict, Optional

from app.core.constants import MODALITY_BASE_WEIGHTS


def fuse_modalities(
    image_result: Optional[Dict[str, Any]] = None,
    video_result: Optional[Dict[str, Any]] = None,
    text_result: Optional[Dict[str, Any]] = None,
    voice_nlp_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Dynamic weighted multimodal fusion across whichever modalities yielded valid signals.
    Normalizes weights across present modalities so Image-only, Text-only, Voice+Image,
    or all 4 modalities work seamlessly.
    """
    inputs: Dict[str, Dict[str, Any]] = {}
    if video_result and video_result.get("present") and video_result.get("top_category"):
        inputs["video"] = video_result
    if image_result and image_result.get("present") and image_result.get("top_category"):
        inputs["image"] = image_result
    if text_result and text_result.get("present") and text_result.get("top_category"):
        inputs["text"] = text_result
    if (
        voice_nlp_result
        and voice_nlp_result.get("present")
        and voice_nlp_result.get("top_category")
    ):
        inputs["voice"] = voice_nlp_result

    if not inputs:
        return {
            "category": "other",
            "confidence": 0.0,
            "modality_conflict": False,
            "needs_manual_triage": True,
            "normalized_weights": {},
            "fused_scores": {},
        }

    raw_weight_sum = sum(MODALITY_BASE_WEIGHTS[m] for m in inputs)
    norm_weights = {
        m: round(MODALITY_BASE_WEIGHTS[m] / raw_weight_sum, 4) for m in inputs
    }

    fused_scores: Dict[str, float] = defaultdict(float)
    top_votes: Dict[str, str] = {}

    for modality, res in inputs.items():
        w = MODALITY_BASE_WEIGHTS[modality] / raw_weight_sum
        top_votes[modality] = str(res["top_category"])
        scores = res.get("class_scores") or {
            str(res["top_category"]): float(res.get("confidence", 0.5))
        }
        for cls_name, score in scores.items():
            fused_scores[cls_name] += w * float(score)

    best_category, best_score = max(fused_scores.items(), key=lambda kv: kv[1])
    unique_votes = set(v for v in top_votes.values() if v != "other")
    modality_conflict = len(unique_votes) > 1

    confidence = round(min(1.0, best_score), 4)
    needs_manual_triage = confidence < 0.45

    return {
        "category": best_category,
        "confidence": confidence,
        "modality_conflict": modality_conflict,
        "needs_manual_triage": needs_manual_triage,
        "normalized_weights": norm_weights,
        "fused_scores": {k: round(v, 4) for k, v in fused_scores.items()},
    }
