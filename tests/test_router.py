import pytest

from fydp.pipeline.router import question_kind, route


@pytest.mark.parametrize("text,expected", [
    ("Where did I leave my keys?", "memory"),
    ("Where’s my phone?", "memory"),
    ("Is my phone on the sofa?", "memory"),
    ("Is the bottle open?", "memory"),
    ("Was Rafi here?", "memory"),
    ("Did Nadia come in?", "memory"),
    ("Is Rafi here?", "memory"),
    ("Is anyone with me?", "memory"),
    ("What time is it?", "off-topic"),
    ("What's the date today?", "off-topic"),
    ("Did I miss the news?", "off-topic"),      # off-topic words win over "did"
    ("Tell me about Paris", "off-topic"),
    ("Who is the president?", "off-topic"),
    ("Explain this to me", "off-topic"),        # ... and over scene words
    ("What is in front of me?", "scene"),
    ("What is this?", "scene"),
    ("Can you read this label?", "scene"),
    ("What colour is this shirt?", "scene"),
    ("Is the light on?", "scene"),
    ("What does the label say?", "scene"),
    ("What's the weather like today?", "off-topic"),
    ("Tell me a joke", "off-topic"),
    ("Is there somewhere nice to eat?", "off-topic"),
])
def test_route(text, expected):
    assert route(text) == expected


@pytest.mark.parametrize("text,kind", [("Where are my keys?", "where"), ("Is my mug on the desk?", "yesno"),
                                       ("Was Rafi here?", "yesno"), ("Did I leave the stove on?", "yesno")])
def test_question_kind(text, kind):
    assert question_kind(text) == kind
