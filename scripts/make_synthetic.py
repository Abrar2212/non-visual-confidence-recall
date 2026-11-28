"""Generate synthetic sessions (photos, scripts, questions) into demo_data/."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.data.synthetic import make_synthetic

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic.yaml"


def main() -> None:
    """Parse args and generate."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    print(make_synthetic(load_config(args.config)))


if __name__ == "__main__":
    main()
