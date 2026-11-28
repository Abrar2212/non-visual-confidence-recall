"""Load YAML configs: follow `extends`, deep-merge, resolve `paths:` from each file's own folder."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Return `base` updated with `override`; nested dicts merge, anything else (lists too) replaces."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(value: str, folder: Path) -> str:
    # POSIX-absolute paths (Colab's /content/...) stay as written, even when loaded on Windows.
    if value.startswith("/") or Path(value).is_absolute():
        return value
    return str((folder / value).resolve())


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a config file plus everything it `extends` into one dict."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if raw.get("paths"):
        raw["paths"] = {k: _resolve(str(v), path.parent) for k, v in raw["paths"].items()}
    cfg = deep_merge(load_config(path.parent / parent), raw) if parent else raw
    cfg["config_path"] = str(path)
    return cfg
