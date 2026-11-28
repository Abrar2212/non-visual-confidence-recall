import json

from fydp.data.vizwiz import build_sft, majority_answer, select_items, to_sft_record
from fydp.models.base import parse_json
from fydp.models.prompts import SYSTEM, UNKNOWN_ANSWER, answer_prompt

ITEM = {"image": "VizWiz_train_00000001.jpg", "question": "What is this?", "answerable": 1,
        "answers": [{"answer": "Soup can"}, {"answer": "soup can"}, {"answer": "tin"}, {"answer": "soup can"}]}


def test_majority_answer_and_agreement():
    assert majority_answer(ITEM["answers"]) == ("soup can", 0.75)
    assert majority_answer([{"answer": "red"}, {"answer": "blue"}, {"answer": "blue"}, {"answer": "red"}]) == ("red", 0.5)
    assert majority_answer([{"answer": "unanswerable"}] * 3 + [{"answer": "x"}]) == (UNKNOWN_ANSWER, 0.75)
    assert majority_answer([]) == (UNKNOWN_ANSWER, 0.0)


def test_record_uses_the_inference_scene_prompt_and_full_json_target(tmp_path):
    system, user, assistant = to_sft_record(ITEM, tmp_path)["messages"]
    assert system["content"][0]["text"] == SYSTEM
    assert user["content"][0] == {"type": "image", "image": str(tmp_path / ITEM["image"])}
    assert user["content"][1]["text"] == answer_prompt("What is this?")
    target = json.loads(assistant["content"][0]["text"])
    assert target == {"answer": "soup can", "visible": "clear", "directness": 1, "confidence": 0.8}  # 0.75 -> 0.1 steps
    parsed = parse_json(assistant["content"][0]["text"])
    assert (parsed.answer, parsed.visible, parsed.directness) == ("soup can", 1.0, 1.0)


def test_unanswerable_items_teach_not_visible(tmp_path):
    target = json.loads(to_sft_record({**ITEM, "answerable": 0}, tmp_path)["messages"][2]["content"][0]["text"])
    assert (target["answer"], target["visible"], target["directness"]) == (UNKNOWN_ANSWER, "not visible", 0)


def test_select_items_takes_the_configured_mix():
    items = [{**ITEM, "image": f"{i}.jpg", "answerable": int(i % 3 != 0)} for i in range(30)]
    picked = select_items(items, 5, 2, seed=1)
    assert sum(i["answerable"] for i in picked) == 5 and len(picked) == 7
    assert picked == select_items(items, 5, 2, seed=1)


def test_build_sft_writes_one_line_per_item(tmp_path):
    ann = tmp_path / "train.json"
    ann.write_text(json.dumps([ITEM, ITEM, ITEM]))
    out = tmp_path / "out" / "sft.jsonl"
    assert build_sft(ann, tmp_path, out, n_answerable=2) == 2
    assert len(out.read_text().splitlines()) == 2
