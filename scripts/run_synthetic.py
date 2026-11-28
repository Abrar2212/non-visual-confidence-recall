"""Run the whole SYNTHETIC DEMO DATA pipeline in order (Windows-safe replacement for run_demo.sh)."""
import argparse
import time
from pathlib import Path

from fydp.config import load_config
from fydp.data.ground_truth import write_ground_truth
from fydp.data.synthetic import make_synthetic
from fydp.evaluation.runner import run_evaluation, run_reliability
from fydp.memory.ingest import build_db
from fydp.memory.retrieval import tune
from fydp.pipeline.answering import run_models

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic.yaml"


def main() -> None:
    """Parse args and run every step, printing a one-line summary per step."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    cfg = load_config(args.config)
    steps = [
        ("make_synthetic", lambda: make_synthetic(cfg)),
        ("make_gt_from_script", lambda: f"{len(write_ground_truth(cfg))} questions"),
        ("p1_build_db --augment", lambda: build_db(cfg, augment=True)),
        ("p1_tune_retrieval", lambda: tune(cfg)[1]),
        ("p2_run_models", lambda: run_models(cfg, fresh=True)),
        ("p3_reliability", lambda: f"{len(run_reliability(cfg))} metric rows"),
        ("p4_evaluate", lambda: run_evaluation(cfg)[["answerer", "classifier", "confident_error_always_answer",
                                                    "confident_error_system", "coverage"]].round(3).to_dict("records")),
    ]
    for name, step in steps:
        t0 = time.time()
        result = step()
        print(f"[{name}] {result} ({time.time() - t0:.1f}s)")
    print(f"results in {cfg['paths']['results']}")


if __name__ == "__main__":
    main()
