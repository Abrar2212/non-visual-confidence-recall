"""Phase 1: save IP-camera snapshots into data/sessions/<session>/ until Ctrl+C."""
import argparse
import sys
from datetime import datetime
from pathlib import Path

from fydp.config import load_config
from fydp.data.capture import capture_loop
from fydp.paths import Paths

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and run the capture loop."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--session", default=datetime.now().strftime("%Y%m%d_%H%M"),
                    help="session id (an existing session is resumed)")
    ap.add_argument("--max-shots", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = cfg["capture"]
    if not c.get("ipcam_url"):
        sys.exit(f"set capture.ipcam_url in {args.config}")
    folder = Paths.from_config(cfg).session(args.session)
    try:
        n = capture_loop(c["ipcam_url"], folder, c["interval_s"], c["timeout_s"], args.max_shots)
        print(f"saved {n} frames to {folder}")
    except KeyboardInterrupt:
        print(f"\nstopped; frames are in {folder}")


if __name__ == "__main__":
    main()
