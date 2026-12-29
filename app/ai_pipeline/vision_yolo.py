import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from app.ai_pipeline.model_registry import model_registry
from app.core.config import settings
from app.core.constants import YOLO_CLASS_ALIASES
from app.services.storage_service import storage_service

logger = logging.getLogger(__name__)


def _normalize_class(raw_name: str) -> Optional[str]:
    key = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    return YOLO_CLASS_ALIASES.get(key)


def _draw_annotations(
    image_path: Path,
    detections: List[Dict[str, Any]],
) -> Optional[str]:
    """Draw bounding boxes with PIL so annotated evidence always works without OpenCV."""
    try:
        with Image.open(image_path).convert("RGB") as img:
            draw = ImageDraw.Draw(img)
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                label = f"{det['class_name']} {det['confidence']:.2f}"
                draw.rectangle([x1, y1, x2, y2], outline="#EF4444", width=3)
                text_y = max(0, y1 - 18)
                draw.rectangle([x1, text_y, x1 + max(len(label) * 7, 60), text_y + 18], fill="#EF4444")
                draw.text((x1 + 4, text_y + 3), label, fill="#FFFFFF")

            out_name = f"{uuid.uuid4().hex}_annotated.jpg"
            out_path = storage_service.annotated_dir / out_name
            img.save(out_path, format="JPEG", quality=88)
            return out_path.relative_to(storage_service.base_dir).as_posix()
    except Exception as exc:
        logger.warning("Failed to draw annotations on %s: %s", image_path, exc)
        return None


def analyze_image(image_path: Path) -> Dict[str, Any]:
    """Run YOLO detection on a single image and save an annotated copy if boxes found."""
    model = model_registry.get_yolo()
    if model is None:
        return {
            "engine": model_registry.yolo_engine,
            "present": False,
            "detections": [],
            "annotated_rel_path": None,
            "top_category": None,
            "confidence": 0.0,
            "total_area_ratio": 0.0,
            "detection_count": 0,
            "class_scores": {},
        }

    try:
        with Image.open(image_path) as img:
            width, height = img.size
        img_area = max(float(width * height), 1.0)

        results = model.predict(
            source=str(image_path),
            conf=settings.YOLO_CONF_THRESHOLD,
            iou=settings.YOLO_IOU_THRESHOLD,
            verbose=False,
        )
    except Exception as exc:
        logger.exception("YOLO image inference failed on %s", image_path)
        return {
            "engine": model_registry.yolo_engine,
            "present": False,
            "error": str(exc),
            "detections": [],
            "annotated_rel_path": None,
            "top_category": None,
            "confidence": 0.0,
            "total_area_ratio": 0.0,
            "detection_count": 0,
            "class_scores": {},
        }

    detections: List[Dict[str, Any]] = []
    class_scores: Dict[str, float] = {}
    total_area_ratio = 0.0

    for res in results:
        names = res.names or {}
        boxes = res.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_idx = int(box.cls[0].item())
            raw_name = str(names.get(cls_idx, f"class_{cls_idx}"))
            mapped_name = _normalize_class(raw_name)
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area

            detections.append(
                {
                    "raw_class": raw_name,
                    "class_name": mapped_name or raw_name,
                    "is_civic_class": mapped_name is not None,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(area_ratio, 4),
                }
            )

            if mapped_name:
                total_area_ratio += area_ratio
                class_scores[mapped_name] = max(class_scores.get(mapped_name, 0.0), conf)

    annotated_rel: Optional[str] = None
    if detections:
        annotated_rel = _draw_annotations(image_path, detections)

    top_category: Optional[str] = None
    top_conf = 0.0
    if class_scores:
        top_category, top_conf = max(class_scores.items(), key=lambda kv: kv[1])

    civic_count = sum(1 for d in detections if d["is_civic_class"])
    return {
        "engine": model_registry.yolo_engine,
        "present": top_category is not None,
        "detections": detections,
        "annotated_rel_path": annotated_rel,
        "top_category": top_category,
        "confidence": round(top_conf, 4),
        "total_area_ratio": round(min(total_area_ratio, 1.0), 4),
        "detection_count": civic_count,
        "class_scores": {k: round(v, 4) for k, v in class_scores.items()},
    }


def predict_on_pil_frame(frame_rgb: Any) -> Tuple[List[Dict[str, Any]], float]:
    """Helper used by video_processor for in-memory numpy RGB frames."""
    model = model_registry.get_yolo()
    if model is None:
        return [], 0.0

    h, w = frame_rgb.shape[:2]
    frame_area = max(float(h * w), 1.0)
    results = model.predict(
        source=frame_rgb,
        conf=settings.YOLO_CONF_THRESHOLD,
        iou=settings.YOLO_IOU_THRESHOLD,
        verbose=False,
    )

    dets: List[Dict[str, Any]] = []
    total_area = 0.0
    for res in results:
        names = res.names or {}
        if res.boxes is None:
            continue
        for box in res.boxes:
            cls_idx = int(box.cls[0].item())
            raw_name = str(names.get(cls_idx, f"class_{cls_idx}"))
            mapped = _normalize_class(raw_name)
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
            if mapped:
                total_area += area_ratio
            dets.append(
                {
                    "raw_class": raw_name,
                    "class_name": mapped or raw_name,
                    "is_civic_class": mapped is not None,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                    "area_ratio": round(area_ratio, 4),
                }
            )
    return dets, min(total_area, 1.0)
