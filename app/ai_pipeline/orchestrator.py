import logging
import time
from typing import Any, Dict, Optional

from app.ai_pipeline.fusion_engine import fuse_modalities
from app.ai_pipeline.nlp_analyzer import analyze_text
from app.ai_pipeline.severity_engine import compute_severity_and_priority
from app.ai_pipeline.speech_stt import transcribe_audio
from app.ai_pipeline.video_processor import analyze_video
from app.ai_pipeline.vision_yolo import analyze_image
from app.core.constants import MediaType, ProcessingStatus, WorkflowStatus
from app.core.database import SessionLocal
from app.models.ai_analysis import AIAnalysis
from app.models.complaint import Complaint
from app.services.complaint_service import log_status_change
from app.services.duplicate_service import find_duplicate_complaint
from app.services.geo_service import reverse_geocode
from app.services.notification_service import create_notification
from app.services.routing_service import calculate_sla_due_at, resolve_department
from app.services.storage_service import storage_service

logger = logging.getLogger(__name__)


def _set_stage(db, complaint: Complaint, stage: str, status: str | None = None) -> None:
    complaint.processing_stage = stage
    if status:
        complaint.processing_status = status
    db.commit()


def run_ai_pipeline(complaint_id: int, db_session_factory=None) -> None:
    """
    Synchronous background worker invoked by FastAPI BackgroundTasks (runs in threadpool
    so the async API event loop stays non-blocking).
    """
    start_ts = time.perf_counter()
    factory = db_session_factory or SessionLocal
    db = factory()
    try:
        complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
        if not complaint:
            logger.warning("Pipeline aborted: complaint %s not found", complaint_id)
            return

        _set_stage(db, complaint, "initializing", ProcessingStatus.RUNNING.value)

        image_result: Optional[Dict[str, Any]] = None
        video_result: Optional[Dict[str, Any]] = None
        voice_stt_result: Optional[Dict[str, Any]] = None
        voice_nlp_result: Optional[Dict[str, Any]] = None

        all_detections: list[dict[str, Any]] = []
        frames_analyzed = 0
        vision_engine: Optional[str] = None
        speech_engine: Optional[str] = None

        # 1. Image YOLO Detection
        image_media = [m for m in complaint.media if m.media_type == MediaType.IMAGE.value]
        if image_media:
            _set_stage(db, complaint, "running_yolo_image")
            best_area = 0.0
            total_det_count = 0
            merged_class_scores: Dict[str, float] = {}
            for media in image_media:
                res = analyze_image(storage_service.abs_path(media.file_path))
                vision_engine = res.get("engine")
                if res.get("annotated_rel_path"):
                    media.annotated_path = res["annotated_rel_path"]
                all_detections.extend(res.get("detections", []))
                best_area = max(best_area, float(res.get("total_area_ratio", 0.0)))
                total_det_count += int(res.get("detection_count", 0))
                for cls_name, sc in (res.get("class_scores") or {}).items():
                    merged_class_scores[cls_name] = max(merged_class_scores.get(cls_name, 0.0), sc)
            top_cat, top_conf = (
                max(merged_class_scores.items(), key=lambda kv: kv[1])
                if merged_class_scores
                else (None, 0.0)
            )
            image_result = {
                "engine": vision_engine,
                "present": top_cat is not None,
                "top_category": top_cat,
                "confidence": top_conf,
                "class_scores": merged_class_scores,
                "total_area_ratio": best_area,
                "detection_count": total_det_count,
            }

        # 2. Video Frame Sampling + YOLO Aggregation
        video_media = [m for m in complaint.media if m.media_type == MediaType.VIDEO.value]
        if video_media:
            _set_stage(db, complaint, "processing_video")
            media = video_media[0]
            video_result = analyze_video(storage_service.abs_path(media.file_path))
            vision_engine = vision_engine or video_result.get("engine")
            frames_analyzed = int(video_result.get("frames_analyzed", 0))
            if video_result.get("duration_sec") is not None:
                media.duration_sec = video_result["duration_sec"]
            if video_result.get("annotated_rel_path"):
                media.annotated_path = video_result["annotated_rel_path"]
            all_detections.extend(video_result.get("detections", []))

        # 3. Voice Speech-to-Text (with automatic English translation)
        audio_media = [m for m in complaint.media if m.media_type == MediaType.AUDIO.value]
        if audio_media:
            _set_stage(db, complaint, "transcribing_voice")
            voice_stt_result = transcribe_audio(storage_service.abs_path(audio_media[0].file_path))
            speech_engine = voice_stt_result.get("engine")
            if voice_stt_result.get("english_transcript"):
                voice_nlp_result = analyze_text(voice_stt_result["english_transcript"])

        # 4. Text NLP (also builds combined embedding for duplicate detection)
        _set_stage(db, complaint, "analyzing_text")
        text_result = analyze_text(complaint.description_text)
        combined_parts = [
            p
            for p in [
                complaint.description_text,
                voice_stt_result.get("english_transcript") if voice_stt_result else None,
            ]
            if p and p.strip()
        ]
        combined_nlp = analyze_text(" ".join(combined_parts)) if combined_parts else text_result

        # 5. Multimodal Fusion
        _set_stage(db, complaint, "fusing_modalities")
        fusion = fuse_modalities(
            image_result=image_result,
            video_result=video_result,
            text_result=text_result,
            voice_nlp_result=voice_nlp_result,
        )
        predicted_category = fusion["category"]
        fused_confidence = float(fusion["confidence"])

        visual_area_ratio = max(
            float((image_result or {}).get("total_area_ratio", 0.0)),
            float((video_result or {}).get("total_area_ratio", 0.0)),
        )
        detection_count = int((image_result or {}).get("detection_count", 0)) + int(
            (video_result or {}).get("detection_count", 0)
        )
        nlp_urgency = float(combined_nlp.get("urgency_score", 0.0))

        # 6. Reverse Geocoding
        _set_stage(db, complaint, "geocoding")
        if complaint.latitude is not None and complaint.longitude is not None:
            address_text, ward = reverse_geocode(complaint.latitude, complaint.longitude)
            complaint.address_text = address_text
            complaint.ward = ward

        # 7. Duplicate Detection
        _set_stage(db, complaint, "checking_duplicates")
        dup_parent, dup_dist, dup_sim = find_duplicate_complaint(
            db=db,
            complaint=complaint,
            category=predicted_category,
            text_embedding=combined_nlp.get("embedding"),
        )

        # 8. Explainable Severity & Priority Scoring
        _set_stage(db, complaint, "scoring_severity")
        sev_score, priority, breakdown = compute_severity_and_priority(
            category=predicted_category,
            fused_confidence=fused_confidence,
            visual_area_ratio=visual_area_ratio,
            detection_count=detection_count,
            nlp_urgency_score=nlp_urgency,
            report_count=1,
        )

        complaint.predicted_category = predicted_category
        complaint.final_category = predicted_category
        complaint.severity_score = sev_score
        complaint.priority = priority

        # 9. Department Routing & SLA
        dept = resolve_department(db, predicted_category)
        if dept:
            complaint.department_id = dept.id
        complaint.sla_due_at = calculate_sla_due_at(priority, complaint.created_at)

        if dup_parent:
            complaint.parent_complaint_id = dup_parent.id
            complaint.workflow_status = WorkflowStatus.DUPLICATE_LINKED.value
            breakdown["duplicate_match"] = {
                "parent_id": dup_parent.id,
                "parent_tracking_code": dup_parent.tracking_code,
                "distance_meters": dup_dist,
                "similarity": dup_sim,
            }

            # Boost parent report count and recalculate parent severity/priority
            dup_parent.report_count += 1
            parent_ai = (
                db.query(AIAnalysis).filter(AIAnalysis.complaint_id == dup_parent.id).first()
            )
            parent_inputs = (
                (parent_ai.score_breakdown or {}).get("inputs", {}) if parent_ai else {}
            )
            new_p_score, new_p_priority, new_p_breakdown = compute_severity_and_priority(
                category=dup_parent.final_category or dup_parent.predicted_category or "other",
                fused_confidence=float(parent_inputs.get("fused_confidence", 0.5)),
                visual_area_ratio=float(parent_inputs.get("visual_area_ratio", 0.0)),
                detection_count=int(parent_inputs.get("detection_count", 0)),
                nlp_urgency_score=float(parent_inputs.get("nlp_urgency_score", 0.0)),
                report_count=dup_parent.report_count,
            )
            dup_parent.severity_score = new_p_score
            dup_parent.priority = new_p_priority
            dup_parent.sla_due_at = calculate_sla_due_at(new_p_priority, dup_parent.created_at)
            if parent_ai:
                parent_ai.score_breakdown = new_p_breakdown

            log_status_change(
                db,
                complaint.id,
                WorkflowStatus.DUPLICATE_LINKED.value,
                old_status=WorkflowStatus.OPEN.value,
                remarks=f"Linked to existing issue {dup_parent.tracking_code} ({dup_dist}m away, sim={dup_sim}).",
            )
            create_notification(
                db,
                user_id=complaint.user_id,
                complaint_id=complaint.id,
                title="Report Linked to Existing Issue",
                message=(
                    f"Your report {complaint.tracking_code} matched {dup_parent.tracking_code} "
                    f"({dup_dist}m away). It has been upvoted (count: {dup_parent.report_count}) "
                    f"and priority updated to {new_p_priority.upper()}."
                ),
            )
            create_notification(
                db,
                user_id=dup_parent.user_id,
                complaint_id=dup_parent.id,
                title="Your Issue Was Upvoted",
                message=(
                    f"Another citizen reported the same issue near your complaint "
                    f"{dup_parent.tracking_code}. Total reports: {dup_parent.report_count}."
                ),
            )
        elif fusion["needs_manual_triage"]:
            complaint.workflow_status = WorkflowStatus.NEEDS_MANUAL_TRIAGE.value
            log_status_change(
                db,
                complaint.id,
                WorkflowStatus.NEEDS_MANUAL_TRIAGE.value,
                old_status=WorkflowStatus.OPEN.value,
                remarks=f"Low fused confidence ({fused_confidence:.2f}); routed for manual review.",
            )
        else:
            complaint.workflow_status = WorkflowStatus.OPEN.value
            log_status_change(
                db,
                complaint.id,
                WorkflowStatus.OPEN.value,
                old_status=WorkflowStatus.OPEN.value,
                remarks=(
                    f"AI categorized as '{predicted_category}' "
                    f"(conf={fused_confidence:.2f}, severity={sev_score}, priority={priority})."
                ),
            )

        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)

        # Persist AIAnalysis row (upsert)
        analysis = db.query(AIAnalysis).filter(AIAnalysis.complaint_id == complaint.id).first()
        if not analysis:
            analysis = AIAnalysis(complaint_id=complaint.id)
            db.add(analysis)

        analysis.yolo_detections = all_detections
        analysis.frames_analyzed = frames_analyzed
        analysis.vision_engine = vision_engine
        analysis.detected_language = (
            voice_stt_result.get("detected_language") if voice_stt_result else None
        )
        analysis.voice_transcript_raw = (
            voice_stt_result.get("raw_transcript") if voice_stt_result else None
        )
        analysis.voice_transcript_en = (
            voice_stt_result.get("english_transcript") if voice_stt_result else None
        )
        analysis.speech_engine = speech_engine
        analysis.nlp_keywords = combined_nlp.get("keywords")
        analysis.nlp_urgency_score = nlp_urgency
        analysis.text_embedding = combined_nlp.get("embedding")
        analysis.nlp_engine = combined_nlp.get("engine")
        analysis.modality_results = {
            "image": {k: v for k, v in (image_result or {}).items() if k != "embedding"}
            if image_result
            else None,
            "video": {k: v for k, v in (video_result or {}).items() if k not in ("detections",)}
            if video_result
            else None,
            "text": {k: v for k, v in (text_result or {}).items() if k != "embedding"}
            if text_result
            else None,
            "voice": {k: v for k, v in (voice_stt_result or {}).items()}
            if voice_stt_result
            else None,
            "fusion": fusion,
        }
        analysis.fused_confidence = fused_confidence
        analysis.modality_conflict = bool(fusion["modality_conflict"])
        analysis.score_breakdown = breakdown
        analysis.ai_error = None
        analysis.inference_time_ms = elapsed_ms

        complaint.processing_stage = "completed"
        complaint.processing_status = ProcessingStatus.COMPLETED.value
        db.commit()
    except Exception as exc:
        logger.exception("AI pipeline failed for complaint %s", complaint_id)
        db.rollback()
        complaint = db.query(Complaint).filter(Complaint.id == complaint_id).first()
        if complaint:
            complaint.processing_status = ProcessingStatus.FAILED.value
            complaint.processing_stage = "failed"
            complaint.workflow_status = WorkflowStatus.NEEDS_MANUAL_TRIAGE.value
            analysis = db.query(AIAnalysis).filter(AIAnalysis.complaint_id == complaint.id).first()
            if not analysis:
                analysis = AIAnalysis(complaint_id=complaint.id)
                db.add(analysis)
            analysis.ai_error = str(exc)
            db.commit()
    finally:
        db.close()
