"""Phase 3: reliability features, 5 classifiers with nested GroupKFold + Platt -> results/p3."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.evaluation.runner import run_reliability

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and run phase 3."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    print(run_reliability(load_config(args.config)).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
