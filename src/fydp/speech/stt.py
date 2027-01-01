"""Speech to text with faster-whisper and optional mic capture (pip install -r requirements-models.txt)."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def record_wav(seconds: float, out_path: str | Path, sample_rate: int = 16000) -> Path:
    """Record mono 16 kHz 16-bit PCM audio from the default microphone."""
    try:
        import sounddevice as sd  # optional dependency, imported only when used
    except ImportError as exc:
        raise RuntimeError("Microphone capture needs 'sounddevice' (pip install -r requirements-models.txt).") from exc
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(seconds * sample_rate)))
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return out


def transcribe(wav_path: str | Path, model_size: str = "small") -> str:
    """Transcribe an English recording to text."""
    from faster_whisper import WhisperModel  # optional dependency, imported only when used

    segments, _ = WhisperModel(model_size, device="auto", compute_type="int8").transcribe(str(wav_path), language="en")
    return " ".join(s.text.strip() for s in segments).strip()
