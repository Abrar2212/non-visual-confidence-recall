"""VizWiz VQA annotations -> chat-format SFT jsonl, built with the same prompt as inference."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from fydp.models.prompts import SYSTEM, UNKNOWN_ANSWER, answer_prompt, format_target

_NO_ANSWER = {"unanswerable", "unsuitable", "unsuitable image"}


def majority_answer(answers: list[dict]) -> tuple[str, float]:
    """Most common annotator answer (ties -> first seen) and the share of annotators who gave it."""
    texts = [a["answer"].strip().lower() for a in answers if str(a.get("answer", "")).strip()]
    if not texts:
        return UNKNOWN_ANSWER, 0.0
    answer, count = Counter(texts).most_common(1)[0]
    return (UNKNOWN_ANSWER if answer in _NO_ANSWER else answer), count / len(texts)


def to_sft_record(item: dict, image_dir: Path) -> dict:
    """One VizWiz item as a system/user(image+prompt)/assistant(JSON target) conversation."""
    answer, conf = majority_answer(item.get("answers", []))
    if not item.get("answerable", 1):
        answer = UNKNOWN_ANSWER
    return {"messages": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image", "image": str(image_dir / item["image"])},
                                     {"type": "text", "text": answer_prompt(item["question"], 1)}]},
        {"role": "assistant", "content": [{"type": "text", "text": format_target(answer, conf)}]},
    ]}


def build_sft(annotations: Path, image_dir: Path, out: Path, limit: int | None = None) -> int:
    """Write the SFT jsonl; returns the number of records."""
    items = json.loads(Path(annotations).read_text(encoding="utf-8"))[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(to_sft_record(item, Path(image_dir))) + "\n")
    return len(items)
