import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from app.ai_pipeline.model_registry import model_registry

logger = logging.getLogger(__name__)


def _find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _convert_to_wav16k(audio_path: Path) -> Optional[Path]:
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "wav",
            str(tmp_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        if res.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            return None
        return tmp_path
    except Exception as exc:
        logger.warning("ffmpeg conversion failed: %s", exc)
        tmp_path.unlink(missing_ok=True)
        return None


def transcribe_audio(audio_path: Path) -> Dict[str, Any]:
    """
    Transcribe voice complaint via faster-whisper with automatic language detection
    and English translation when spoken in a regional language.
    """
    model = model_registry.get_whisper()
    if model is None:
        return {
            "engine": model_registry.whisper_engine,
            "present": False,
            "detected_language": None,
            "raw_transcript": None,
            "english_transcript": None,
            "confidence": 0.0,
        }

    wav_path = _convert_to_wav16k(audio_path)
    target_path = wav_path or audio_path

    try:
        segments, info = model.transcribe(str(target_path), beam_size=3, vad_filter=True)
        raw_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        lang = getattr(info, "language", "en") or "en"
        lang_prob = float(getattr(info, "language_probability", 0.75) or 0.75)

        english_text = raw_text
        if raw_text and lang.lower() != "en":
            en_segments, _ = model.transcribe(
                str(target_path),
                task="translate",
                beam_size=3,
                vad_filter=True,
            )
            translated = " ".join(
                seg.text.strip() for seg in en_segments if seg.text.strip()
            ).strip()
            if translated:
                english_text = translated

        return {
            "engine": model_registry.whisper_engine,
            "present": bool(english_text),
            "detected_language": lang,
            "raw_transcript": raw_text or None,
            "english_transcript": english_text or None,
            "confidence": round(min(max(lang_prob, 0.35), 0.98), 4) if english_text else 0.0,
        }
    except Exception as exc:
        logger.exception("Whisper transcription failed on %s", audio_path)
        return {
            "engine": model_registry.whisper_engine,
            "present": False,
            "error": str(exc),
            "detected_language": None,
            "raw_transcript": None,
            "english_transcript": None,
            "confidence": 0.0,
        }
    finally:
        if wav_path and wav_path.exists():
            wav_path.unlink(missing_ok=True)
