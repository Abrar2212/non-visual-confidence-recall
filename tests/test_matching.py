import pytest

from fydp.evaluation.matching import agree, canonical, conflict, is_correct


@pytest.mark.parametrize("answer,gold,ok", [
    ("couch", "sofa", True),
    ("On the couch.", "sofa", True),
    ("dining table", "kitchen table", True),
    ("shelf in the kitchen", "kitchen shelf", True),     # all gold words present, any order
    ("in the bag", "bag", True),
    ("kitchn shelf", "kitchen shelf", True),             # fuzzy >= 0.85
    ("table", "kitchen table", False),
    ("kitchen table", "kitchen shelf", False),
    ("desk", "sofa", False),
    ("Yes, it is.", "yes", True),
    ("yep", "yes", True),
    ("no", "yes", False),
    ("open", "open", True),
    ("switched on", "on", True),
])
def test_grading_rule(answer, gold, ok):
    assert is_correct(answer, gold) is ok


@pytest.mark.parametrize("answer", ["not visible", "Not visible.", "I can't see it", "unknown", "I don't know", ""])
def test_not_visible_is_never_correct(answer):
    assert not is_correct(answer, "sofa")
    assert not is_correct(answer, answer)
    assert not is_correct(answer, "no")


def test_unanswerable_question_has_no_correct_answer():
    assert not is_correct("sofa", "")


def test_agree_is_symmetric_and_treats_two_not_visibles_as_agreeing():
    assert agree("on the desk", "desk") and agree("desk", "on the desk")
    assert agree("not visible", "I can't see it")
    assert not agree("not visible", "desk")
    assert not agree("desk", "sofa")


def test_conflict_ignores_photos_that_do_not_show_it():
    assert conflict("on the desk", ["desk", "on the desk"]) is False
    assert conflict("on the desk", ["desk", "not visible"]) is False
    assert conflict("on the desk", ["sofa", "desk"]) is True          # an older photo disagrees
    assert conflict("on the bag", ["desk"]) is True                     # joint disagrees with a photo
    assert conflict("not visible", ["not visible", "not visible"]) is False


def test_canonical_does_not_re_expand_canonical_words():
    assert canonical("kitchen counter") == "kitchen counter"
    assert canonical("countertop") == "kitchen counter"
