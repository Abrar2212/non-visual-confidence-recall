from dataclasses import fields

import pandas as pd

from fydp.data.ground_truth import Question, build_ground_truth, evidence_window, latest_event, load_questions
from fydp.paths import Paths

EVENTS = pd.DataFrame([(10.0, "keys", "sofa"), (50.0, "keys", "desk"), (100.0, "keys", "bed")],
                      columns=["t", "object", "location"])


def test_latest_event_is_the_last_one_strictly_before_the_ask():
    assert latest_event(EVENTS, "keys", 60)["location"] == "desk"
    assert latest_event(EVENTS, "keys", 50)["location"] == "sofa"  # an event at the ask time does not count
    assert latest_event(EVENTS, "keys", 1000)["location"] == "bed"
    assert latest_event(EVENTS, "keys", 5) is None
    assert latest_event(EVENTS, "wallet", 60) is None


def test_latest_event_time_tie_goes_to_the_later_row():
    tied = pd.DataFrame([(10.0, "keys", "sofa"), (10.0, "keys", "desk")], columns=["t", "object", "location"])
    assert latest_event(tied, "keys", 20)["location"] == "desk"


def test_evidence_window_runs_from_event_and_never_past_the_ask():
    photos = pd.DataFrame({"photo_id": ["a", "b", "c", "d"], "t": [40.0, 50.0, 110.0, 111.0]})
    assert evidence_window(photos, 50, 1000, 60) == ["b", "c"]
    assert evidence_window(photos, 50, 90, 60) == ["b"]
    assert evidence_window(photos, 200, 1000, 60) == []


def _write_session(paths: Paths) -> None:
    sid = "s01"
    paths.photos_dir(sid).mkdir(parents=True)
    pd.DataFrame([(10, "keys", "sofa"), (500, "keys", "desk"), (20, "wallet", "bed")],
                 columns=["t", "object", "location"]).to_csv(paths.script_csv(sid), index=False)
    pd.DataFrame({"photo_id": ["p0", "p1", "p2", "p3"], "t": [15, 30, 505, 520], "file": ["x.jpg"] * 4}).to_csv(
        paths.photos_csv(sid), index=False)
    pd.DataFrame([(600, "Where are my keys?", "keys", "where", ""),
                  (100, "Where are my keys?", "keys", "where", ""),
                  (3000, "Is my wallet on the bed?", "wallet", "yesno", "bed"),
                  (700, "Where is my umbrella?", "umbrella", "where", ""),
                  (900, "Are my keys on the sofa?", "keys", "yesno", "sofa")],
                 columns=["t", "question", "object", "qtype", "location"]).to_csv(paths.questions_csv(sid), index=False)


def test_build_ground_truth_answers_evidence_and_tags(tmp_path):
    paths = Paths(tmp_path / "data", tmp_path / "results", tmp_path / "models")
    _write_session(paths)
    gt = build_ground_truth(paths, window_s=60, stale_s=1800).set_index("qid")
    assert list(gt.index) == [f"s01_q{i:03d}" for i in range(5)]
    assert gt.loc["s01_q000", ["gt_answer", "evidence_ids", "tags"]].tolist() == ["desk", "p2;p3", "moved"]
    assert gt.loc["s01_q001", ["gt_answer", "evidence_ids", "tags"]].tolist() == ["sofa", "p0;p1", ""]
    assert gt.loc["s01_q002", ["gt_answer", "evidence_ids", "tags"]].tolist() == ["yes", "p1", "stale"]
    assert gt.loc["s01_q003", ["gt_answer", "evidence_ids", "tags"]].tolist() == ["", "", "unanswerable"]
    assert gt.loc["s01_q004", ["gt_answer", "tags"]].tolist() == ["no", "moved"]


def test_load_questions_exposes_no_answer_or_evidence(tmp_path):
    paths = Paths(tmp_path / "data", tmp_path / "results", tmp_path / "models")
    _write_session(paths)
    build_ground_truth(paths, 60, 1800).to_csv(paths.ground_truth, index=False)
    questions = load_questions(paths.ground_truth)
    assert [f.name for f in fields(Question)] == ["qid", "session_id", "t", "text"]
    assert questions[0] == Question("s01_q000", "s01", 600.0, "Where are my keys?")
