"""Live demo: ask by text (--text) or a recording (--wav); the reply is printed and spoken."""
import argparse
import sys
from pathlib import Path

from fydp.config import load_config
from fydp.pipeline.live import reply
from fydp.speech.stt import transcribe
from fydp.speech.tts import speak

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "demo_laptop.yaml"


def main() -> None:
    """Parse args and answer one question."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--text", help="the question as text")
    ap.add_argument("--wav", help="the question as a recording (needs requirements-models.txt)")
    ap.add_argument("--session", help="session id (default: latest in memory.db)")
    ap.add_argument("--at", type=float, help="ask time in seconds since session start (default: now)")
    ap.add_argument("--model", help="answerer name (default: first in config)")
    ap.add_argument("--image", help="frame for scene questions (default: latest photo)")
    ap.add_argument("--no-speak", action="store_true")
    args = ap.parse_args()
    if not (args.text or args.wav):
        sys.exit("give --text or --wav")
    cfg = load_config(args.config)
    question = args.text or transcribe(args.wav, cfg["speech"]["whisper_model"])
    answer = reply(cfg, question, args.session, args.at, args.model, args.image)
    print(f"Q: {question}\nA: {answer}")
    if not args.no_speak:
        speak(answer, cfg["speech"]["tts_rate"])


if __name__ == "__main__":
    main()
