"""Phase 1: grid-search retrieval (Recall@K, MRR) and save the best settings."""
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
    table, best = tune(load_config(args.config))
    print(table.sort_values(["recall_at_k", "mrr"], ascending=False).head(5).to_string(index=False))
    print(f"best: {best}")


if __name__ == "__main__":
    main()
