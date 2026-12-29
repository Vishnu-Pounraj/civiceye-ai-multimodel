import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Singleton lazy loader for YOLO, faster-whisper, and SentenceTransformer."""

    def __init__(self) -> None:
        self._yolo_model: Any = None
        self._yolo_attempted: bool = False
        self._yolo_engine: str = "unavailable"

        self._whisper_model: Any = None
        self._whisper_attempted: bool = False
        self._whisper_engine: str = "unavailable"

        self._sentence_model: Any = None
        self._sentence_attempted: bool = False
        self._sentence_engine: str = "keyword_hash_fallback"

    def preload_all(self) -> None:
        """Optional startup warmup called when AI_LOAD_ON_STARTUP=true."""
        self.get_yolo()
        self.get_whisper()
        self.get_sentence_model()

    def get_yolo(self) -> Optional[Any]:
        if self._yolo_attempted:
            return self._yolo_model
        self._yolo_attempted = True
        try:
            from ultralytics import YOLO  # type: ignore

            custom_path = Path(settings.YOLO_MODEL_PATH)
            if custom_path.exists():
                self._yolo_model = YOLO(str(custom_path))
                self._yolo_engine = f"yolo_custom:{custom_path.name}"
                logger.info("Loaded custom YOLO weights from %s", custom_path)
            else:
                self._yolo_model = YOLO(settings.YOLO_FALLBACK_MODEL)
                self._yolo_engine = f"yolo_pretrained:{settings.YOLO_FALLBACK_MODEL}"
                logger.info(
                    "Custom weights %s not found; loaded fallback %s",
                    custom_path,
                    settings.YOLO_FALLBACK_MODEL,
                )
        except Exception as exc:
            logger.warning("YOLO unavailable (%s). Image/video detection skipped.", exc)
            self._yolo_model = None
            self._yolo_engine = "unavailable"
        return self._yolo_model

    @property
    def yolo_engine(self) -> str:
        return self._yolo_engine

    def get_whisper(self) -> Optional[Any]:
        if self._whisper_attempted:
            return self._whisper_model
        self._whisper_attempted = True
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._whisper_model = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type=settings.WHISPER_COMPUTE_TYPE,
            )
            self._whisper_engine = f"faster_whisper:{settings.WHISPER_MODEL_SIZE}"
            logger.info("Loaded faster-whisper model (%s)", settings.WHISPER_MODEL_SIZE)
        except Exception as exc:
            logger.warning("faster-whisper unavailable (%s). Voice STT skipped.", exc)
            self._whisper_model = None
            self._whisper_engine = "unavailable"
        return self._whisper_model

    @property
    def whisper_engine(self) -> str:
        return self._whisper_engine

    def get_sentence_model(self) -> Optional[Any]:
        if self._sentence_attempted:
            return self._sentence_model
        self._sentence_attempted = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._sentence_model = SentenceTransformer(settings.SENTENCE_MODEL_NAME)
            self._sentence_engine = f"sentence_transformers:{settings.SENTENCE_MODEL_NAME}"
            logger.info("Loaded SentenceTransformer (%s)", settings.SENTENCE_MODEL_NAME)
        except Exception as exc:
            logger.warning(
                "sentence-transformers unavailable (%s). Using keyword + hashing embedding fallback.",
                exc,
            )
            self._sentence_model = None
            self._sentence_engine = "keyword_hash_fallback"
        return self._sentence_model

    @property
    def sentence_engine(self) -> str:
        return self._sentence_engine

    def status_report(self) -> Dict[str, Any]:
        return {
            "yolo": {
                "loaded": self._yolo_model is not None,
                "engine": self._yolo_engine,
            },
            "whisper": {
                "loaded": self._whisper_model is not None,
                "engine": self._whisper_engine,
            },
            "sentence_transformers": {
                "loaded": self._sentence_model is not None,
                "engine": self._sentence_engine,
            },
        }


model_registry = ModelRegistry()
