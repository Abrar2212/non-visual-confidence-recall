"""Thresholds on calibrated P(correct) -> ANSWER / QUALIFY / VERIFY / ABSTAIN, and the threshold grid search.

Rule:  p >= answer -> ANSWER;  p >= qualify -> QUALIFY;  p >= verify -> run the verify stage and apply
the answer/qualify thresholds to its P(correct), else ABSTAIN;  below verify -> ABSTAIN.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Thresholds:
    """answer >= qualify >= verify, all in 0..1."""

    answer: float
    qualify: float
    verify: float


@dataclass(frozen=True)
class Decision:
    """What to say: final action, which stage's answer it uses, its P(correct), and whether VERIFY ran."""

    action: str  # ANSWER | QUALIFY | ABSTAIN
    stage: str   # initial | verify
    p: float
    verified: bool

    @property
    def label(self) -> str:
        """e.g. ANSWER, or VERIFY>ABSTAIN when the verify stage ran first."""
        return f"VERIFY>{self.action}" if self.verified else self.action


LABELS = ["ANSWER", "QUALIFY", "ABSTAIN", "VERIFY>ANSWER", "VERIFY>QUALIFY", "VERIFY>ABSTAIN"]


def decide(p_initial: float, th: Thresholds, verify: Callable[[], float] | None = None) -> Decision:
    """Apply the threshold rule; `verify` runs the verify stage lazily and returns its P(correct)."""
    if p_initial >= th.answer:
        return Decision("ANSWER", "initial", p_initial, False)
    if p_initial >= th.qualify:
        return Decision("QUALIFY", "initial", p_initial, False)
    if p_initial < th.verify or verify is None:
        return Decision("ABSTAIN", "initial", p_initial, False)
    p_v = verify()
    if p_v >= th.answer:
        return Decision("ANSWER", "verify", p_v, True)
    if p_v >= th.qualify:
        return Decision("QUALIFY", "verify", p_v, True)
    return Decision("ABSTAIN", "verify", p_v, True)


def utility(d: Decision, correct_initial: bool, correct_verify: bool, u: dict) -> float:
    """Utility of one decision given whether each stage's answer was right."""
    correct = correct_verify if d.stage == "verify" else correct_initial
    value = {"ANSWER": u["answer_correct"] if correct else u["answer_wrong"],
             "QUALIFY": u["qualify_correct"] if correct else u["qualify_wrong"],
             "ABSTAIN": u["abstain"]}[d.action]
    return value - (u["verify_cost"] if d.verified else 0.0)


def decide_all(p_i: list[float], p_v: list[float], th: Thresholds) -> list[Decision]:
    """Decisions for many questions whose verify-stage P(correct) is already known."""
    return [decide(a, th, lambda b=b: b) for a, b in zip(p_i, p_v)]


def mean_utility(p_i: list[float], p_v: list[float], c_i: list[bool], c_v: list[bool], th: Thresholds,
                 u: dict) -> float:
    """Average utility of a threshold setting."""
    ds = decide_all(p_i, p_v, th)
    return sum(utility(d, a, b, u) for d, a, b in zip(ds, c_i, c_v)) / max(1, len(ds))


def search_thresholds(p_i: list[float], p_v: list[float], c_i: list[bool], c_v: list[bool], u: dict,
                      step: float) -> tuple[Thresholds, float]:
    """Grid-search answer >= qualify >= verify for the best mean utility (ties -> first in grid order)."""
    grid = [round(i * step, 10) for i in range(int(round(1 / step)) + 1)]
    best: tuple[Thresholds, float] | None = None
    for a in grid:
        for q in (g for g in grid if g <= a):
            for v in (g for g in grid if g <= q):
                th = Thresholds(a, q, v)
                score = mean_utility(p_i, p_v, c_i, c_v, th, u)
                if best is None or score > best[1] + 1e-12:
                    best = (th, score)
    return best
