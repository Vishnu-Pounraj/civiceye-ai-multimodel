from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    APP_NAME: str = "CivicEye AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    # Database (MySQL 8 via PyMySQL)
    DATABASE_URL: str = (
        "mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/civiceye_ai?charset=utf8mb4"
    )

    # Security
    SECRET_KEY: str = "dev-only-secret-change-in-env-file-minimum-32-chars"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    # CORS
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Storage & Limits
    STORAGE_DIR: str = "storage"
    MAX_IMAGE_MB: int = 10
    MAX_VIDEO_MB: int = 50
    MAX_AUDIO_MB: int = 15
    MAX_VIDEO_DURATION_SEC: int = 45

    # AI Pipeline
    AI_LOAD_ON_STARTUP: bool = False
    YOLO_MODEL_PATH: str = "ml_training/weights/best.pt"
    YOLO_FALLBACK_MODEL: str = "yolo11n.pt"
    YOLO_CONF_THRESHOLD: float = 0.30
    YOLO_IOU_THRESHOLD: float = 0.45
    WHISPER_MODEL_SIZE: str = "base"
    WHISPER_COMPUTE_TYPE: str = "int8"
    SENTENCE_MODEL_NAME: str = "all-MiniLM-L6-v2"

    # Video
    VIDEO_SAMPLE_INTERVAL_SEC: float = 1.2
    VIDEO_MAX_FRAMES: int = 15
    VIDEO_BLUR_THRESHOLD: float = 60.0

    # Duplicate Detection & Geo
    DUPLICATE_WINDOW_DAYS: int = 14
    DUPLICATE_SIMILARITY_THRESHOLD: float = 0.78
    ENABLE_REVERSE_GEOCODING: bool = True
    GEOCODE_TIMEOUT_SEC: float = 3.0

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def storage_path(self) -> Path:
        return Path(self.STORAGE_DIR)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
