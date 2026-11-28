"""Text to speech with pyttsx3 (optional; prints the text when it is not installed)."""
from __future__ import annotations


def speak(text: str, rate: int = 175) -> None:
    """Say `text` aloud."""
    try:
        import pyttsx3  # optional dependency
    except ImportError:
        print(f"[tts not installed] {text}")
        return
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.say(text)
    engine.runAndWait()
