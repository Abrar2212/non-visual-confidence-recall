"""Full synthetic pipeline in a temp folder must reproduce golden_results/ (exact or 1e-9)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden_results"
MODELS = ["mock_base", "mock_ft", "mock_gemma"]

pytestmark = pytest.mark.skipif(
    not GOLDEN.exists(),
    reason="no golden_results/: run scripts/run_synthetic.py on a known-good commit, copy demo_results/ to golden_results/")


@pytest.fixture(scope="module")
def fresh(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("synthetic")
    cfg = tmp / "synthetic_tmp.yaml"
    cfg.write_text(f"extends: {(ROOT / 'configs' / 'synthetic.yaml').as_posix()}\n"
                   f"paths:\n  data: {(tmp / 'data').as_posix()}\n  results: {(tmp / 'results').as_posix()}\n"
                   f"  models: {(tmp / 'models').as_posix()}\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_synthetic.py"), "--config", str(cfg)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return tmp / "results"


def _same_csv(rel: str, fresh: Path) -> None:
    pd.testing.assert_frame_equal(pd.read_csv(fresh / rel), pd.read_csv(GOLDEN / rel),
                                  check_exact=False, rtol=0, atol=1e-9)


def _same_json(rel: str, fresh: Path) -> None:
    got, want = (json.loads((root / rel).read_text(encoding="utf-8")) for root in (fresh, GOLDEN))
    assert got.keys() == want.keys()
    for k in want:
        assert got[k] == pytest.approx(want[k], abs=1e-9) if isinstance(want[k], float) else got[k] == want[k], k


def test_retrieval_choice(fresh):
    _same_json("p1/best_retrieval.json", fresh)


def test_metrics_matrix(fresh):
    _same_csv("p3/metrics_matrix.csv", fresh)


@pytest.mark.parametrize("model", MODELS)
def test_thresholds(fresh, model):
    _same_json(f"p4/{model}/thresholds.json", fresh)


@pytest.mark.parametrize("model", MODELS)
def test_decision_matrix(fresh, model):
    _same_csv(f"p4/{model}/decision_matrix.csv", fresh)


def test_summary(fresh):
    _same_csv("p4/summary.csv", fresh)
