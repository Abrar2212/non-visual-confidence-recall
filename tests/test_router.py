import pytest

from fydp.pipeline.router import question_kind, route


@pytest.mark.parametrize("text,expected", [
    ("Where did I leave my keys?", "memory"),
    ("Where’s my phone?", "memory"),
    ("Is my phone on the sofa?", "memory"),
    ("Did I put my glasses on the desk?", "memory"),
    ("What is in front of me?", "scene"),
    ("Can you read this label?", "scene"),
    ("What colour is this shirt?", "scene"),
    ("What's the weather like today?", "off-topic"),
    ("Tell me a joke", "off-topic"),
    ("Is there somewhere nice to eat?", "off-topic"),
])
def test_route(text, expected):
    assert route(text) == expected


@pytest.mark.parametrize("text,kind", [("Where are my keys?", "where"), ("Is my mug on the desk?", "yesno"),
                                       ("Are my keys on the sofa?", "yesno"), ("Did I leave the stove on?", "yesno")])
def test_question_kind(text, kind):
    assert question_kind(text) == kind
