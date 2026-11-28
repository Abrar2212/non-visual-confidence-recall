"""Phase 1: build results/p1/memory.db (quality, dedup, captions, evidence repair)."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.memory.ingest import build_db

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and build the db."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--augment", action="store_true", help="replace a seeded fraction of photos with degraded copies")
    args = ap.parse_args()
    print(build_db(load_config(args.config), augment=args.augment))


if __name__ == "__main__":
    main()
