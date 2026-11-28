"""Phase 2: every answerer on every question, initial + verify stages -> results/p2/<model>/answers.jsonl.

Resumable: questions already answered are skipped (use --fresh to start over).
"""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.pipeline.answering import run_models

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and run the models."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--skip-verify", action="store_true", help="initial stage only (smoke test, not the real run)")
    ap.add_argument("--fresh", action="store_true", help="delete existing answers first")
    args = ap.parse_args()
    print(run_models(load_config(args.config), args.limit, args.skip_verify, args.fresh))


if __name__ == "__main__":
    main()
