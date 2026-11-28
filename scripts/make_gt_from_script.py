"""Build data/ground_truth.csv from each session's script.csv + questions.csv."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.data.ground_truth import write_ground_truth

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and write the ground truth."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    df = write_ground_truth(load_config(args.config))
    tags = df["tags"].str.split(";").explode().replace("", "none").value_counts()
    print(f"{len(df)} questions | qtype: {df['qtype'].value_counts().to_dict()} | tags: {tags.to_dict()}")


if __name__ == "__main__":
    main()
