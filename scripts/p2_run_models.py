"""Phase 2: run every answerer model on every question -> results/p2/<model>/answers.jsonl."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.pipeline.answering import run_models

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and run the models."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    print(run_models(load_config(args.config)))


if __name__ == "__main__":
    main()
