"""Build VLM clients from cfg['models']."""
from __future__ import annotations

from fydp.models.base import VLMClient
from fydp.models.mock import MockVLM
from fydp.models.openai_compat import OpenAICompatClient
from fydp.paths import Paths


def build_client(spec: dict, cfg: dict) -> VLMClient:
    """One client from a model spec ({name, type, ...})."""
    name = spec.get("name") or spec["model"]
    if spec["type"] == "openai_compat":
        return OpenAICompatClient(name, spec["model"], spec["base_url"], spec.get("timeout_s", 180),
                                  spec.get("temperature", 0.0), spec.get("max_tokens", 256))
    if spec["type"] == "mock":
        return MockVLM(name, Paths.from_config(cfg).synthetic_truth, spec.get("skill", 0.8), cfg["seed"],
                       spec.get("overconf", 0.0))
    raise ValueError(f"unknown model type {spec['type']!r} for {name!r} (expected openai_compat or mock)")


def build_captioner(cfg: dict) -> VLMClient:
    """The captioner used to build memory.db."""
    return build_client(cfg["models"]["captioner"], cfg)


def build_answerers(cfg: dict) -> list[VLMClient]:
    """Every answerer model to compare, in config order."""
    return [build_client(spec, cfg) for spec in cfg["models"]["answerers"]]
