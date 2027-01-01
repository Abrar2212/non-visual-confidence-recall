from pathlib import Path

import pytest
import yaml

from fydp.config import deep_merge, load_config
from fydp.paths import Paths

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEVICE_FILES = {"pc": {"extends", "paths", "capture"}, "colab": {"extends", "paths"},
                "demo_laptop": {"extends", "paths"}, "synthetic": None}


def test_deep_merge_merges_dicts_and_replaces_lists():
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2], "s": 1}
    assert deep_merge(base, {"a": {"y": 3}, "l": [9]}) == {"a": {"x": 1, "y": 3}, "l": [9], "s": 1}
    assert base["a"]["y"] == 2  # input untouched


@pytest.mark.parametrize("name", DEVICE_FILES)
def test_device_configs_load_with_every_base_section(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    base = load_config(CONFIGS / "base.yaml")
    assert "extends" not in cfg
    assert set(cfg["paths"]) == {"data", "results", "models"}
    assert set(base) - {"config_path"} <= set(cfg)
    assert cfg["models"]["answerers"]
    Paths.from_config(cfg)


@pytest.mark.parametrize("name,allowed", [(k, v) for k, v in DEVICE_FILES.items() if v])
def test_device_files_hold_only_paths_and_device_values(name, allowed):
    raw = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    assert set(raw) <= allowed
    assert raw["extends"] == "base.yaml"


def test_relative_paths_resolve_from_the_config_folder():
    cfg = load_config(CONFIGS / "synthetic.yaml")
    assert Path(cfg["paths"]["data"]) == (ROOT / "demo_data").resolve()


def test_posix_absolute_paths_are_kept_on_any_os():
    paths = load_config(CONFIGS / "colab.yaml")["paths"]
    assert paths["data"] == "/content/data"
    assert paths["models"] == "/content/drive/MyDrive/FYDP_data/models"


def test_lists_replace_so_synthetic_uses_only_mock_models():
    cfg = load_config(CONFIGS / "synthetic.yaml")
    assert [m["type"] for m in cfg["models"]["answerers"]] == ["mock", "mock", "mock"]
    assert cfg["reliability"]["classifiers"] == load_config(CONFIGS / "base.yaml")["reliability"]["classifiers"]


def test_extends_chain_and_per_file_path_resolution(tmp_path):
    (tmp_path / "parent").mkdir()
    (tmp_path / "parent" / "a.yaml").write_text("x: {y: 1}\npaths: {data: d, results: r, models: m}\n")
    (tmp_path / "b.yaml").write_text("extends: parent/a.yaml\nx: {z: 2}\npaths: {results: out}\n")
    cfg = load_config(tmp_path / "b.yaml")
    assert cfg["x"] == {"y": 1, "z": 2}
    assert Path(cfg["paths"]["data"]) == (tmp_path / "parent" / "d").resolve()
    assert Path(cfg["paths"]["results"]) == (tmp_path / "out").resolve()
