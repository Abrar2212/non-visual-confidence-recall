"""Speech to text with faster-whisper (optional: pip install -r requirements-models.txt)."""
from __future__ import annotations

from pathlib import Path


def transcribe(wav_path: str | Path, model_size: str = "small") -> str:
    """Transcribe an English recording to text."""
    from faster_whisper import WhisperModel  # optional dependency, imported only when used

    segments, _ = WhisperModel(model_size, device="auto", compute_type="int8").transcribe(str(wav_path), language="en")
    return " ".join(s.text.strip() for s in segments).strip()
