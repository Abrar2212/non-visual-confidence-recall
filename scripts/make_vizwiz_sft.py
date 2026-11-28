"""VizWiz -> SFT jsonl (same prompt as inference): train = n_answerable + n_unanswerable, val = n_val items."""
import argparse
from pathlib import Path

from fydp.config import load_config
from fydp.data.vizwiz import build_sft
from fydp.paths import Paths

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pc.yaml"


def main() -> None:
    """Parse args and write the jsonl."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--split", default="train", choices=["train", "val"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths, v = Paths.from_config(cfg), cfg["vizwiz"]
    sizes = (v["n_answerable"], v["n_unanswerable"]) if args.split == "train" else (v["n_val"], 0)
    out = paths.vizwiz_sft(args.split)
    n = build_sft(paths.vizwiz_annotations(args.split), paths.vizwiz_images(args.split), out, *sizes, cfg["seed"])
    print(f"wrote {n} records to {out}")


if __name__ == "__main__":
    main()
