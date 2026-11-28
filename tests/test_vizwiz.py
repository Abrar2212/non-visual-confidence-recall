import json

from fydp.data.vizwiz import build_sft, majority_answer, to_sft_record
from fydp.models.base import parse_json
from fydp.models.prompts import SYSTEM, UNKNOWN_ANSWER, answer_prompt

ITEM = {"image": "VizWiz_train_00000001.jpg", "question": "What is this?", "answerable": 1,
        "answers": [{"answer": "Soup can"}, {"answer": "soup can"}, {"answer": "tin"}, {"answer": "soup can"}]}


def test_majority_answer_and_agreement():
    assert majority_answer(ITEM["answers"]) == ("soup can", 0.75)
    assert majority_answer([{"answer": "red"}, {"answer": "blue"}, {"answer": "blue"}, {"answer": "red"}]) == ("red", 0.5)
    assert majority_answer([{"answer": "unanswerable"}] * 3 + [{"answer": "x"}]) == (UNKNOWN_ANSWER, 0.75)
    assert majority_answer([]) == (UNKNOWN_ANSWER, 0.0)


def test_record_uses_the_inference_prompt_and_a_parseable_target(tmp_path):
    rec = to_sft_record(ITEM, tmp_path)
    system, user, assistant = rec["messages"]
    assert system["content"][0]["text"] == SYSTEM
    assert user["content"][0] == {"type": "image", "image": str(tmp_path / ITEM["image"])}
    assert user["content"][1]["text"] == answer_prompt("What is this?", 1)
    target = parse_json(assistant["content"][0]["text"])
    assert (target.answer, target.confidence) == ("soup can", 0.75)


def test_not_answerable_items_teach_not_visible(tmp_path):
    rec = to_sft_record({**ITEM, "answerable": 0}, tmp_path)
    assert parse_json(rec["messages"][2]["content"][0]["text"]).answer == UNKNOWN_ANSWER


def test_build_sft_writes_one_line_per_item(tmp_path):
    ann = tmp_path / "train.json"
    ann.write_text(json.dumps([ITEM, ITEM, ITEM]))
    out = tmp_path / "out" / "sft.jsonl"
    assert build_sft(ann, tmp_path, out, limit=2) == 2
    assert len(out.read_text().splitlines()) == 2
