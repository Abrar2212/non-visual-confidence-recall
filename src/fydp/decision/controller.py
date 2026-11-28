"""Decision controller (CLAUDE.md section 3) and the precision-target threshold rule.

p >= tau_A -> ANSWER;  tau_Q <= p < tau_A -> QUALIFY;  p < tau_Q -> VERIFY once (new evidence, same VLM),
then p >= tau_A -> ANSWER, tau_Q <= p -> QUALIFY, else ABSTAIN. Never more than one VERIFY.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Thresholds:
    """tau_A >= tau_Q, on calibrated P(correct)."""

    answer: float
    qualify: float


@dataclass(frozen=True)
class Decision:
    """Final action, which stage's answer it speaks, that stage's P(correct), and whether VERIFY ran."""

    action: str  # ANSWER | QUALIFY | ABSTAIN
    stage: str   # initial | verify
    p: float
    verified: bool

    @property
    def label(self) -> str:
        """e.g. ANSWER, or VERIFY>ABSTAIN when the verify stage ran first."""
        return f"VERIFY>{self.action}" if self.verified else self.action


LABELS = ["ANSWER", "QUALIFY", "VERIFY>ANSWER", "VERIFY>QUALIFY", "VERIFY>ABSTAIN", "ABSTAIN"]


def decide(p_initial: float, th: Thresholds, verify: Callable[[], float] | None = None) -> Decision:
    """Apply the rule; `verify` collects new evidence, re-runs the VLM and returns the new p (None: unavailable)."""
    if p_initial >= th.answer:
        return Decision("ANSWER", "initial", p_initial, False)
    if p_initial >= th.qualify:
        return Decision("QUALIFY", "initial", p_initial, False)
    if verify is None:
        return Decision("ABSTAIN", "initial", p_initial, False)
    p_v = verify()
    if p_v >= th.answer:
        return Decision("ANSWER", "verify", p_v, True)
    if p_v >= th.qualify:
        return Decision("QUALIFY", "verify", p_v, True)
    return Decision("ABSTAIN", "verify", p_v, True)


def replay(p_i: list[float], p_v: list[float | None], th: Thresholds) -> list[Decision]:
    """Decisions for stored answers (p_v None = no verify stage stored)."""
    return [decide(a, th, None if b is None else (lambda b=b: b)) for a, b in zip(p_i, p_v)]


def precision(decisions: list[Decision], c_i: list[bool], c_v: list[bool], action: str) -> tuple[float | None, int]:
    """Share of `action` decisions whose spoken answer was correct, and how many there were."""
    hits = [(cv if d.stage == "verify" else ci) for d, ci, cv in zip(decisions, c_i, c_v) if d.action == action]
    return (sum(hits) / len(hits) if hits else None), len(hits)


def choose_thresholds(p_i: list[float], p_v: list[float | None], c_i: list[bool], c_v: list[bool],
                      answer_target: float, qualify_target: float, step: float) -> tuple[Thresholds, list[dict]]:
    """Lowest tau_A with ANSWER precision >= target, then lowest tau_Q <= tau_A with QUALIFY precision >= target.

    tau_A is searched with no QUALIFY band (tau_Q = tau_A). With no qualifying value, tau_A = 1 + step (never
    ANSWER) and tau_Q = tau_A (no QUALIFY band). Returns the thresholds and the tuning table.
    """
    grid = [round(i * step, 10) for i in range(int(round(1 / step)) + 1)]
    table, tau_a, tau_q = [], None, None
    for a in grid:
        prec, n = precision(replay(p_i, p_v, Thresholds(a, a)), c_i, c_v, "ANSWER")
        table.append({"threshold": "tau_A", "value": a, "precision": prec, "n": n})
        if tau_a is None and prec is not None and prec >= answer_target:
            tau_a = a
    tau_a = round(1 + step, 10) if tau_a is None else tau_a
    for q in (g for g in grid if g < tau_a):
        prec, n = precision(replay(p_i, p_v, Thresholds(tau_a, q)), c_i, c_v, "QUALIFY")
        table.append({"threshold": "tau_Q", "value": q, "precision": prec, "n": n})
        if tau_q is None and prec is not None and prec >= qualify_target:
            tau_q = q
    return Thresholds(tau_a, tau_a if tau_q is None else tau_q), table
