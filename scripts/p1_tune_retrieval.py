"""Phase 1: grid-search retrieval on retrieval.tune_sessions; report Recall@K/MRR on the held-out sessions."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.memory.retrieval import tune

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and tune."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    held, best = tune(load_config(args.config))
    print(held.round(3).to_string(index=False))
    print(f"best: {best}")


if __name__ == "__main__":
    main()
