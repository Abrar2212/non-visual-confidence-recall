"""Client for any OpenAI-compatible chat endpoint (Ollama /v1, vLLM)."""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

import requests

from fydp.models.base import VLMClient
from fydp.models.prompts import SYSTEM


def _data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(Path(path).read_bytes()).decode('ascii')}"


class OpenAICompatClient(VLMClient):
    """POSTs to {base_url}/chat/completions with images as base64 data URLs."""

    def __init__(self, name: str, model: str, base_url: str, timeout_s: float = 180.0,
                 temperature: float = 0.0, max_tokens: int = 256, api_key: str = "ollama"):
        self.name, self.model, self.base_url = name, model, base_url.rstrip("/")
        self.timeout_s, self.temperature, self.max_tokens, self.api_key = timeout_s, temperature, max_tokens, api_key

    def chat(self, prompt: str, image_paths: list[str]) -> str:
        """One chat completion; raises on HTTP errors."""
        content = [{"type": "text", "text": prompt}]
        content += [{"type": "image_url", "image_url": {"url": _data_url(p)}} for p in image_paths]
        try:
            r = requests.post(f"{self.base_url}/chat/completions", timeout=self.timeout_s,
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              json={"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                                    "messages": [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": content}]})
        except requests.ConnectionError as e:
            raise RuntimeError(f"cannot reach {self.base_url} for {self.name}: is Ollama running (`ollama serve`)?") from e
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""
