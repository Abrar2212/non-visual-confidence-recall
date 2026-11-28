"""Print ground truth next to one model's initial and verify answers."""
import argparse
from pathlib import Path

import pandas as pd

from fydp.config import load_config
from fydp.evaluation.runner import answers_table

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and print the table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--model", default=None, help="answerer name (default: first in config)")
    ap.add_argument("--limit", type=int, default=30, help="rows to show")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = answers_table(cfg, args.model or cfg["models"]["answerers"][0]["name"])
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(df.head(args.limit).to_string())
    print(f"initial accuracy {df['ok'].mean():.3f} | verify accuracy {df['ok_v'].mean():.3f} | n={len(df)}")


if __name__ == "__main__":
    main()
