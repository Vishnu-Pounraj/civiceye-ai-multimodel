import re
import uuid
from pathlib import Path
from typing import Set, Tuple

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings
from app.core.constants import (
    ALLOWED_AUDIO_EXTS,
    ALLOWED_IMAGE_EXTS,
    ALLOWED_VIDEO_EXTS,
)


class StorageService:
    """Local filesystem storage abstraction (easy to swap with S3/Cloudinary later)."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or settings.storage_path
        self.raw_dir = self.base_dir / "raw"
        self.annotated_dir = self.base_dir / "annotated"
        self.resolutions_dir = self.base_dir / "resolutions"
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.annotated_dir, self.resolutions_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_ext(filename: str) -> str:
        ext = Path(filename or "").suffix.lower()
        return re.sub(r"[^a-z0-9.]", "", ext)

    async def save_upload(
        self,
        upload: UploadFile,
        kind: str,  # "image" | "video" | "audio" | "resolution_image"
    ) -> Tuple[str, int, str]:
        """Validate extension & size, persist under UUID name, return (rel_path, size, mime)."""
        allowed_map: dict[str, tuple[Set[str], int, Path]] = {
            "image": (ALLOWED_IMAGE_EXTS, settings.MAX_IMAGE_MB, self.raw_dir),
            "video": (ALLOWED_VIDEO_EXTS, settings.MAX_VIDEO_MB, self.raw_dir),
            "audio": (ALLOWED_AUDIO_EXTS, settings.MAX_AUDIO_MB, self.raw_dir),
            "resolution_image": (
                ALLOWED_IMAGE_EXTS,
                settings.MAX_IMAGE_MB,
                self.resolutions_dir,
            ),
        }
        if kind not in allowed_map:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported upload kind: {kind}",
            )

        allowed_exts, max_mb, target_dir = allowed_map[kind]
        original_name = upload.filename or f"upload_{kind}"
        ext = self._safe_ext(original_name)
        if ext not in allowed_exts:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid {kind} file type '{ext}'. Allowed: {sorted(allowed_exts)}",
            )

        max_bytes = max_mb * 1024 * 1024
        file_id = uuid.uuid4().hex
        dest_path = target_dir / f"{file_id}{ext}"

        total_bytes = 0
        try:
            with dest_path.open("wb") as out:
                while chunk := await upload.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        out.close()
                        dest_path.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"{kind.title()} exceeds maximum size of {max_mb} MB",
                        )
                    out.write(chunk)
        finally:
            await upload.close()

        if total_bytes == 0:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded {kind} file is empty",
            )

        rel_path = dest_path.relative_to(self.base_dir).as_posix()
        mime_type = upload.content_type or "application/octet-stream"
        return rel_path, total_bytes, mime_type

    def abs_path(self, rel_path: str) -> Path:
        return self.base_dir / rel_path

    @staticmethod
    def to_url(rel_path: str | None) -> str | None:
        if not rel_path:
            return None
        return f"/media/{rel_path.lstrip('/')}"


storage_service = StorageService()
