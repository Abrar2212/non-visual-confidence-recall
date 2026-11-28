"""VizWiz annotations -> SFT jsonl (same prompt as inference) for notebooks/finetune_qwen3vl.ipynb."""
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
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    paths = Paths.from_config(load_config(args.config))
    out = paths.vizwiz_sft(args.split)
    n = build_sft(paths.vizwiz_annotations(args.split), paths.vizwiz_images(args.split), out, args.limit)
    print(f"wrote {n} records to {out}")


if __name__ == "__main__":
    main()
