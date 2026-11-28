"""Phase 4: thresholds, out-of-fold decisions, bootstrap CIs, ablations and figures -> results/p4."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.evaluation.runner import run_evaluation

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and run phase 4."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    print(run_evaluation(load_config(args.config)).round(4).T.to_string(header=False))


if __name__ == "__main__":
    main()
