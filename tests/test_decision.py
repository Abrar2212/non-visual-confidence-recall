import pytest

from fydp.decision.controller import Decision, Thresholds, decide, search_thresholds, utility
from fydp.decision.responses import (ABSTAIN_REPLY, last_seen_phrase, off_topic_reply, retake_message,
                                     spoken_reply)

TH = Thresholds(answer=0.8, qualify=0.6, verify=0.4)
U = {"answer_correct": 1.0, "answer_wrong": -2.0, "qualify_correct": 0.6, "qualify_wrong": -0.5,
     "abstain": 0.0, "verify_cost": 0.1}


def test_initial_bands_with_inclusive_boundaries():
    assert decide(0.9, TH) == Decision("ANSWER", "initial", 0.9, False)
    assert decide(0.8, TH).action == "ANSWER"
    assert decide(0.7, TH).action == "QUALIFY"
    assert decide(0.6, TH).action == "QUALIFY"
    assert decide(0.3, TH, lambda: 1.0) == Decision("ABSTAIN", "initial", 0.3, False)


def test_verify_then_answer_or_qualify():
    assert decide(0.5, TH, lambda: 0.85) == Decision("ANSWER", "verify", 0.85, True)
    assert decide(0.5, TH, lambda: 0.65).label == "VERIFY>QUALIFY"


def test_verify_then_abstain():
    d = decide(0.5, TH, lambda: 0.2)
    assert d == Decision("ABSTAIN", "verify", 0.2, True)
    assert d.label == "VERIFY>ABSTAIN"


def test_verify_band_without_a_verifier_abstains():
    assert decide(0.5, TH) == Decision("ABSTAIN", "initial", 0.5, False)


def test_verify_stage_runs_only_inside_its_band():
    calls = []
    verifier = lambda: calls.append(1) or 0.9  # noqa: E731
    decide(0.9, TH, verifier)
    decide(0.7, TH, verifier)
    decide(0.1, TH, verifier)
    assert calls == []
    decide(0.45, TH, verifier)
    assert calls == [1]


def test_utility_uses_the_spoken_stage_and_charges_verify():
    assert utility(Decision("ANSWER", "initial", 0.9, False), True, False, U) == 1.0
    assert utility(Decision("ANSWER", "verify", 0.9, True), True, False, U) == pytest.approx(-2.1)
    assert utility(Decision("ABSTAIN", "verify", 0.1, True), True, True, U) == pytest.approx(-0.1)


def test_threshold_search_answers_everything_when_always_right():
    th, u = search_thresholds([0.9] * 4, [0.9] * 4, [True] * 4, [True] * 4, U, 0.1)
    assert u == pytest.approx(1.0)
    assert decide(0.9, th).action == "ANSWER"


def test_threshold_search_abstains_when_always_wrong():
    th, u = search_thresholds([0.9, 0.2], [0.9, 0.2], [False] * 2, [False] * 2, U, 0.1)
    assert u == pytest.approx(0.0)
    assert decide(0.9, th, lambda: 0.9).action == "ABSTAIN"


def test_threshold_search_splits_confident_right_from_unsure_wrong():
    th, u = search_thresholds([0.9, 0.9, 0.2, 0.2], [0.9, 0.9, 0.2, 0.2], [True, True, False, False],
                              [True, True, False, False], U, 0.1)
    assert u == pytest.approx(0.5)
    assert 0.2 < th.answer <= 0.9


@pytest.mark.parametrize("minutes,text", [(None, ""), (0.4, "just now"), (1, "1 minute ago"), (12.4, "12 minutes ago"),
                                          (59.6, "about 1 hour ago"), (61, "about 1 hour ago"),
                                          (150, "about 2 hours ago")])
def test_last_seen_phrase(minutes, text):
    assert last_seen_phrase(minutes) == text


def test_spoken_replies():
    answer, qualify, abstain = (Decision(a, "initial", 0.5, False) for a in ("ANSWER", "QUALIFY", "ABSTAIN"))
    assert spoken_reply(answer, "on the kitchen table", "where", 12) == "I last saw it at the kitchen table, 12 minutes ago."
    assert spoken_reply(answer, "sofa", "where") == "I last saw it at the sofa."
    hedge = spoken_reply(qualify, "sofa", "where", 3)
    assert "not certain" in hedge and "3 minutes ago" in hedge
    assert spoken_reply(abstain, "sofa", "where", 3) == ABSTAIN_REPLY
    assert spoken_reply(answer, "not visible", "where", 3) == ABSTAIN_REPLY  # never "at the not visible"
    assert spoken_reply(answer, "I can't see it", "scene") == ABSTAIN_REPLY
    assert spoken_reply(answer, "yes", "yesno") == "Yes."
    assert spoken_reply(qualify, "no", "yesno") == "Probably no, but I'm not certain."


def test_off_topic_and_retake_replies():
    assert "where are my keys" in off_topic_reply().lower()
    assert "blurry" in retake_message("blurry")
    assert "dark" in retake_message("dark")
