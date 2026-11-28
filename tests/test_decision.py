import pytest

from fydp.decision.controller import Decision, Thresholds, choose_thresholds, decide, precision, replay
from fydp.decision.responses import (ABSTAIN_REPLY, OFF_TOPIC_REPLY, last_seen_phrase, off_topic_reply,
                                     qualify_reason, spoken_reply)

TH = Thresholds(answer=0.8, qualify=0.6)


def test_initial_bands_with_inclusive_boundaries():
    assert decide(0.9, TH) == Decision("ANSWER", "initial", 0.9, False)
    assert decide(0.8, TH).action == "ANSWER"
    assert decide(0.7, TH).action == "QUALIFY"
    assert decide(0.6, TH).action == "QUALIFY"


def test_below_tau_q_verifies_once_then_decides_again():
    assert decide(0.3, TH, lambda: 0.85) == Decision("ANSWER", "verify", 0.85, True)
    assert decide(0.3, TH, lambda: 0.65).label == "VERIFY>QUALIFY"


def test_verify_then_abstain():
    d = decide(0.3, TH, lambda: 0.2)
    assert d == Decision("ABSTAIN", "verify", 0.2, True)
    assert d.label == "VERIFY>ABSTAIN"


def test_no_new_evidence_means_abstain():
    assert decide(0.3, TH) == Decision("ABSTAIN", "initial", 0.3, False)


def test_verify_runs_only_below_tau_q_and_only_once():
    calls = []
    verifier = lambda: calls.append(1) or 0.1  # noqa: E731
    decide(0.9, TH, verifier)
    decide(0.7, TH, verifier)
    assert calls == []
    decide(0.1, TH, verifier)
    assert calls == [1]


def test_precision_counts_the_spoken_stage():
    ds = replay([0.9, 0.3, 0.3], [None, 0.9, 0.1], TH)
    assert [d.label for d in ds] == ["ANSWER", "VERIFY>ANSWER", "VERIFY>ABSTAIN"]
    assert precision(ds, [True, False, False], [False, True, False], "ANSWER") == (1.0, 2)


def test_threshold_rule_picks_lowest_tau_meeting_the_precision_targets():
    p = [0.9, 0.8, 0.6, 0.5, 0.45, 0.3]
    c = [True, True, False, True, True, False]
    th, table = choose_thresholds(p, [None] * 6, c, [False] * 6, 0.9, 0.6, 0.05)
    # ANSWER p >= 0.65 is 2/2 right; tau_A = 0.6 would add a wrong one (2/3)
    # QUALIFY on [0.35, 0.65) is 2/3 right; tau_Q = 0.3 would add a wrong one (2/4)
    assert th == Thresholds(0.65, 0.35)
    assert {r["threshold"] for r in table} == {"tau_A", "tau_Q"}


def test_threshold_rule_never_answers_when_no_threshold_is_precise_enough():
    th, _ = choose_thresholds([0.9, 0.8], [None, None], [False, False], [False, False], 0.9, 0.6, 0.1)
    assert decide(0.9, th).action == "ABSTAIN"


@pytest.mark.parametrize("minutes,text", [(None, ""), (0.4, "just now"), (1, "1 minute ago"), (12.4, "12 minutes ago"),
                                          (59.6, "about 1 hour ago"), (150, "about 2 hours ago")])
def test_last_seen_phrase(minutes, text):
    assert last_seen_phrase(minutes) == text


def test_spoken_replies_follow_the_project_wording():
    answer, qualify, abstain = (Decision(a, "initial", 0.5, False) for a in ("ANSWER", "QUALIFY", "ABSTAIN"))
    assert spoken_reply(answer, "in the bag", "Where are my keys?", True, 5) == "Your keys are in the bag, last seen 5 minutes ago."
    assert spoken_reply(answer, "desk", "Where is my phone?", True, 12) == "Your phone is at the desk, last seen 12 minutes ago."
    assert (spoken_reply(qualify, "on the desk", "Where are my keys?", True, 5, "the photo was blurry or dark")
            == "Probably on the desk, but the photo was blurry or dark. Check by touch.")
    assert spoken_reply(answer, "yes", "Was Rafi here?", True, 8) == "Yes, last seen 8 minutes ago."
    assert spoken_reply(answer, "no", "Was Rafi here?", True, 8) == "No."  # nothing was seen, so no "last seen"
    assert spoken_reply(answer, "red", "What colour is this?", False) == "Red."
    assert spoken_reply(abstain, "sofa", "Where are my keys?", True, 3) == ABSTAIN_REPLY
    assert spoken_reply(answer, "not visible", "Where are my keys?", True, 3) == ABSTAIN_REPLY


def test_qualify_reason_names_the_weakest_evidence():
    assert qualify_reason({"conflict": 1.0}) == "the photos disagree"
    assert qualify_reason({"conflict": 0.0, "image_quality": 0.2}) == "the photo was blurry or dark"
    assert qualify_reason({"conflict": 0.0, "image_quality": 0.9, "visibility": 1.0, "directness": 0.0}) == \
        "I'm guessing from what's nearby"


def test_off_topic_reply_is_the_fixed_sentence():
    assert off_topic_reply() == OFF_TOPIC_REPLY == "I can only answer about things around you or things you've seen."
