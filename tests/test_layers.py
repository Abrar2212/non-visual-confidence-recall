"""Imports go one way: lower layers never import higher ones (RESTRUCTURE.md design rule 7)."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "fydp"
RANK = {"config": 0, "paths": 0, "db": 1, "data": 1, "speech": 1, "memory": 2, "models": 2, "reliability": 3,
        "pipeline": 4, "decision": 4, "evaluation": 4}
# Leaf modules shared downwards on purpose (CLAUDE.md section 3):
# - models/prompts.py: data/vizwiz.py builds fine-tuning data with the inference prompt
# - evaluation/matching.py: features use the same matching rule as grading
ALLOWED = {("data.vizwiz", "models.prompts"), ("reliability.features", "evaluation.matching")}


def _layer(dotted: str) -> str:
    return dotted.split(".")[0]


def _fydp_imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
        elif isinstance(node, ast.Import):
            names += [a.name for a in node.names]
    return [n.removeprefix("fydp.") for n in names if n.startswith("fydp.")]


def test_no_upward_imports():
    bad = []
    for path in SRC.rglob("*.py"):
        mod = ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        if mod == "__init__":
            continue
        bad += [f"{mod} -> {t}" for t in _fydp_imports(path)
                if RANK[_layer(t)] > RANK[_layer(mod)] and (mod, t) not in ALLOWED]
    assert not bad, bad


def test_shared_modules_are_leaves():
    assert _fydp_imports(SRC / "models" / "prompts.py") == []
    assert _fydp_imports(SRC / "evaluation" / "matching.py") == ["models.base"]
