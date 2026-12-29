import logging
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from app.ai_pipeline.model_registry import model_registry
from app.ai_pipeline.vision_yolo import predict_on_pil_frame
from app.core.config import settings
from app.services.storage_service import storage_service

logger = logging.getLogger(__name__)


def analyze_video(video_path: Path) -> Dict[str, Any]:
    """
    Sample keyframes from a video with OpenCV, reject blurry frames via Laplacian
    variance, run YOLO per frame, aggregate consistent detections, and save the
    best annotated frame as visual evidence.
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        logger.warning("opencv-python unavailable. Video processing skipped.")
        return {
            "engine": "opencv_unavailable",
            "present": False,
            "frames_analyzed": 0,
            "duration_sec": None,
            "detections": [],
            "annotated_rel_path": None,
            "top_category": None,
            "confidence": 0.0,
            "total_area_ratio": 0.0,
            "detection_count": 0,
            "class_scores": {},
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "engine": model_registry.yolo_engine,
            "present": False,
            "error": "Unable to open video file",
            "frames_analyzed": 0,
            "duration_sec": None,
            "detections": [],
            "annotated_rel_path": None,
            "top_category": None,
            "confidence": 0.0,
            "total_area_ratio": 0.0,
            "detection_count": 0,
            "class_scores": {},
        }

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round(total_frames / max(fps, 1.0), 2) if total_frames > 0 else None
    step = max(1, int(fps * settings.VIDEO_SAMPLE_INTERVAL_SEC))

    frame_idx = 0
    analyzed = 0
    class_hits: Dict[str, List[float]] = defaultdict(list)
    best_frame_rgb = None
    best_frame_dets: List[Dict[str, Any]] = []
    best_frame_score = -1.0
    best_frame_area = 0.0

    yolo_ready = model_registry.get_yolo() is not None

    try:
        while analyzed < settings.VIDEO_MAX_FRAMES:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            # Laplacian blur filter
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < settings.VIDEO_BLUR_THRESHOLD:
                continue

            analyzed += 1
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if not yolo_ready:
                if best_frame_rgb is None:
                    best_frame_rgb = frame_rgb
                continue

            dets, area_ratio = predict_on_pil_frame(frame_rgb)
            civic_dets = [d for d in dets if d["is_civic_class"]]
            frame_conf_max = 0.0
            for d in civic_dets:
                cls_name = d["class_name"]
                class_hits[cls_name].append(d["confidence"])
                frame_conf_max = max(frame_conf_max, d["confidence"])

            rank = frame_conf_max * (0.5 + area_ratio)
            if civic_dets and rank > best_frame_score:
                best_frame_score = rank
                best_frame_rgb = frame_rgb
                best_frame_dets = dets
                best_frame_area = area_ratio
            elif best_frame_rgb is None:
                best_frame_rgb = frame_rgb
                best_frame_dets = dets
    finally:
        cap.release()

    # Keep classes appearing in >= 2 frames OR single strong hit >= 0.70
    class_scores: Dict[str, float] = {}
    for cls_name, confs in class_hits.items():
        if len(confs) >= 2 or max(confs) >= 0.70:
            class_scores[cls_name] = round(sum(confs) / len(confs), 4)

    annotated_rel: Optional[str] = None
    if best_frame_rgb is not None:
        try:
            img = Image.fromarray(best_frame_rgb)
            draw = ImageDraw.Draw(img)
            for det in best_frame_dets:
                x1, y1, x2, y2 = det["bbox"]
                label = f"{det['class_name']} {det['confidence']:.2f}"
                draw.rectangle([x1, y1, x2, y2], outline="#EF4444", width=3)
                ty = max(0, y1 - 18)
                draw.rectangle([x1, ty, x1 + max(len(label) * 7, 60), ty + 18], fill="#EF4444")
                draw.text((x1 + 4, ty + 3), label, fill="#FFFFFF")
            out_name = f"{uuid.uuid4().hex}_video_best.jpg"
            out_path = storage_service.annotated_dir / out_name
            img.save(out_path, format="JPEG", quality=88)
            annotated_rel = out_path.relative_to(storage_service.base_dir).as_posix()
        except Exception as exc:
            logger.warning("Could not save best video frame: %s", exc)

    top_category: Optional[str] = None
    top_conf = 0.0
    if class_scores:
        top_category, top_conf = max(class_scores.items(), key=lambda kv: kv[1])

    return {
        "engine": model_registry.yolo_engine,
        "present": top_category is not None,
        "frames_analyzed": analyzed,
        "duration_sec": duration_sec,
        "detections": best_frame_dets,
        "annotated_rel_path": annotated_rel,
        "top_category": top_category,
        "confidence": round(top_conf, 4),
        "total_area_ratio": round(best_frame_area, 4),
        "detection_count": sum(1 for d in best_frame_dets if d.get("is_civic_class")),
        "class_scores": class_scores,
    }
