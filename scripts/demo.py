"""Live demo: ask a stored question (--qid), a typed one (--question), a recording (--wav), or mic (--listen N)."""
import argparse
import sys
from pathlib import Path

from fydp.config import load_config
from fydp.paths import Paths
from fydp.pipeline.live import answer_live, question_by_id, question_now
from fydp.speech.stt import record_wav, transcribe
from fydp.speech.tts import speak

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "demo_laptop.yaml"


def main() -> None:
    """Parse args and answer one question."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--qid", help="a question from memory.db, e.g. S03_Q02")
    ap.add_argument("--question", help="the question as text")
    ap.add_argument("--wav", help="the question as a recording (needs requirements-models.txt)")
    ap.add_argument("--listen", type=float, help="record N seconds from the microphone (needs sounddevice)")
    ap.add_argument("--session", help="memory session (default: latest)")
    ap.add_argument("--at", type=float, help="ask time in seconds on the session clock (default: now)")
    ap.add_argument("--image", default="", help="photo file for a scene question")
    ap.add_argument("--ipcam", action="store_true", help="take scene photos (and the VERIFY retake) from capture.ipcam_url")
    ap.add_argument("--vlm", help="answerer name (default: first in config)")
    ap.add_argument("--no-agreement", action="store_true", help="skip the other VLMs (faster; uses the training mean)")
    ap.add_argument("--no-speak", action="store_true")
    args = ap.parse_args()
    if not (args.qid or args.question or args.wav or args.listen):
        sys.exit("give --qid, --question, --wav or --listen")
    cfg = load_config(args.config)
    say = print if args.no_speak else (lambda text: (print(text), speak(text, cfg["speech"]["tts_rate"])))
    if args.qid:
        q = question_by_id(cfg, args.qid)
    else:
        if args.question:
            text = args.question
        else:
            wav_path = args.wav or record_wav(args.listen, Paths.from_config(cfg).live / "mic_question.wav")
            text = transcribe(wav_path, cfg["speech"]["whisper_model"])
        q = question_now(cfg, text, args.session, args.at, str(Path(args.image).resolve()) if args.image else "")
    print(f"Q: {q.text}")
    answer = answer_live(cfg, q, args.vlm, not args.no_agreement, args.ipcam, say)
    print(f"A: {answer}")
    if not args.no_speak:
        speak(answer, cfg["speech"]["tts_rate"])


if __name__ == "__main__":
    main()
