"""VizWiz VQA annotations -> chat-format SFT jsonl, built with the same prompt as inference (scene prompt)."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from fydp.models.prompts import SYSTEM, UNKNOWN_ANSWER, answer_prompt, format_target

_NO_ANSWER = {"unanswerable", "unsuitable", "unsuitable image"}


def majority_answer(answers: list[dict]) -> tuple[str, float]:
    """Most common of the annotator answers (ties -> first seen) and the share who gave it."""
    texts = [a["answer"].strip().lower() for a in answers if str(a.get("answer", "")).strip()]
    if not texts:
        return UNKNOWN_ANSWER, 0.0
    answer, count = Counter(texts).most_common(1)[0]
    return (UNKNOWN_ANSWER if answer in _NO_ANSWER else answer), count / len(texts)


def to_sft_record(item: dict, image_dir: Path) -> dict:
    """One VizWiz item as system / user(image + prompt) / assistant(JSON target).

    Target: answer = majority ("not visible" if unanswerable); visible = clear, or not visible when
    unanswerable; directness = 1 if answerable else 0; confidence = agreement share rounded to 0.1.
    """
    answer, conf = majority_answer(item.get("answers", []))
    answerable = bool(item.get("answerable", 1)) and answer != UNKNOWN_ANSWER
    if not answerable:
        answer = UNKNOWN_ANSWER
    target = format_target(answer, "clear" if answerable else "not visible", int(answerable), conf)
    return {"messages": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image", "image": str(image_dir / item["image"])},
                                     {"type": "text", "text": answer_prompt(item["question"])}]},
        {"role": "assistant", "content": [{"type": "text", "text": target}]},
    ]}


def select_items(items: list[dict], n_answerable: int | None, n_unanswerable: int | None, seed: int) -> list[dict]:
    """Seeded subset: n_answerable answerable + n_unanswerable unanswerable items (None = all of that kind)."""
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    yes = [i for i in shuffled if i.get("answerable", 1)]
    no = [i for i in shuffled if not i.get("answerable", 1)]
    return yes[:n_answerable] + no[:n_unanswerable]


def build_sft(annotations: Path, image_dir: Path, out: Path, n_answerable: int | None = None,
              n_unanswerable: int | None = None, seed: int = 42) -> int:
    """Write the SFT jsonl; returns the number of records."""
    items = select_items(json.loads(Path(annotations).read_text(encoding="utf-8")), n_answerable, n_unanswerable, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(to_sft_record(item, Path(image_dir))) + "\n")
    return len(items)
