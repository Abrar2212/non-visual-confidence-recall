import pytest

from fydp.evaluation.matching import canonical, is_correct


@pytest.mark.parametrize("answer,gt,qtype,ok", [
    ("couch", "sofa", "where", True),
    ("On the couch.", "sofa", "where", True),
    ("dining table", "kitchen table", "where", True),
    ("countertop", "kitchen counter", "where", True),
    ("the kitchen counter", "kitchen counter", "where", True),
    ("basin", "bathroom sink", "where", True),
    ("table", "kitchen table", "where", False),
    ("desk", "sofa", "where", False),
    ("Yes, it is.", "yes", "yesno", True),
    ("yep", "yes", "yesno", True),
    ("No", "no", "yesno", True),
    ("no", "yes", "yesno", False),
    ("sofa", "yes", "yesno", False),
])
def test_synonyms_places_and_yes_no(answer, gt, qtype, ok):
    assert is_correct(answer, gt, qtype) is ok


@pytest.mark.parametrize("answer", ["not visible", "Not visible.", "I can't see it", "unknown", "I don't know", ""])
def test_not_visible_is_never_correct(answer):
    assert not is_correct(answer, "sofa", "where")
    assert not is_correct(answer, answer, "where")
    assert not is_correct(answer, "no", "yesno")


def test_unanswerable_question_has_no_correct_answer():
    assert not is_correct("sofa", "", "where")
    assert not is_correct("no", "", "yesno")


def test_canonical_does_not_re_expand_canonical_words():
    assert canonical("kitchen counter") == "kitchen counter"
    assert canonical("the counter") == "kitchen counter"
