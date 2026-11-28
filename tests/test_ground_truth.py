from dataclasses import fields

import pandas as pd

from fydp.data.ground_truth import (build_ground_truth, evidence_window, load_questions, read_script, subject_of)
from fydp.db.store import Question
from fydp.paths import Paths

SCRIPT = """# 2026-12-01 10:00:00
t_min,event,object,value,note
0,place,keys,desk,start
0,place,mug,kitchen table,lookalike
4,move,keys,kitchen shelf,moved 1st time
6,person_enter,Rafi,,consent given
8,state,bottle,open,
9,person_leave,Rafi,,
11,move,keys,bag,moved 2nd time
14,end,,,
"""
QUESTIONS = """q_id,ask_t_min,type,question
S01_Q01,13,location,Where did I leave my keys?
S01_Q02,7,location,Where are my keys?
S01_Q03,13,location,Are my keys in the bag?
S01_Q04,10,state,Is the bottle open?
S01_Q05,5,person,Was Rafi here?
S01_Q06,9,person,Was Rafi here?
S01_Q07,12,location,Where is my mug?
S01_Q08,13,location,Where is my umbrella?
S01_Q09,10,state,What state is the bottle in?
"""
PERSON_QUESTIONS = """q_id,ask_t_min,type,question
P_PRESENT_IN,7,person,Is Rafi here?
P_PRESENT_LEFT,10,person,Is Rafi here?
P_PAST_LEFT,12,person,Was Rafi here?
P_PAST_BEFORE,5,person,Did Rafi come in?
P_ANYONE_IN,7,person,Is anyone with me?
P_ANYONE_LEFT,10,person,Is anyone with me?
P_ANYONE_PAST,10,person,Was anyone here?
P_NOBODY,7,person,Is Nadia here?
"""


def _cfg(tmp_path) -> dict:
    return {"paths": {"data": str(tmp_path / "data"), "results": str(tmp_path / "res"), "models": str(tmp_path / "m")},
            "ground_truth": {"evidence_window_s": 20, "long_gap_s": 600}, "quality": {"dark_brightness": 0.25}}


def _write(tmp_path) -> Paths:
    paths = Paths.from_config(_cfg(tmp_path))
    paths.scripts.mkdir(parents=True)
    paths.script_csv("S01").write_text(SCRIPT)
    paths.questions_csv("S01").write_text(QUESTIONS)
    paths.photos_dir("S01").mkdir(parents=True)
    # photos at 4:05 / 4:15 / 4:25 (after the 1st move), 11:10 (after the 2nd), 0:10 (after placing)
    rows = [("p_a", 245, "a.jpg"), ("p_b", 255, "b.jpg"), ("p_c", 265, "c.jpg"), ("p_d", 670, "d.jpg"), ("p_e", 10, "e.jpg")]
    for _, _, f in rows:
        from PIL import Image
        Image.new("RGB", (8, 8), (128, 128, 128)).save(paths.photos_dir("S01") / f)
    pd.DataFrame(rows, columns=["photo_id", "t", "file"]).to_csv(paths.photos_csv("S01"), index=False)
    return paths


def test_read_script_parses_clock_and_minutes(tmp_path):
    paths = _write(tmp_path)
    events, start = read_script(paths.script_csv("S01"))
    assert start.isoformat() == "2026-12-01T10:00:00"
    assert events.loc[events.event == "move", "t"].tolist() == [240.0, 660.0]


def test_subject_prefers_the_longest_scripted_name():
    assert subject_of("Where is my phone charger?", {"phone", "phone charger"}) == "phone charger"
    assert subject_of("Was Rafi here?", {"keys", "Rafi"}) == "Rafi"
    assert subject_of("Where is my umbrella?", {"keys"}) is None


def test_evidence_window_runs_from_event_and_never_past_the_ask():
    photos = pd.DataFrame({"photo_id": ["a", "b", "c", "d"], "t": [40.0, 50.0, 70.0, 71.0]})
    assert evidence_window(photos, 50, 1000, 20) == ["b", "c"]
    assert evidence_window(photos, 50, 60, 20) == ["b"]


def test_ground_truth_answers_evidence_and_tags(tmp_path):
    _write(tmp_path)
    gt = build_ground_truth(_cfg(tmp_path)).set_index("question_id")
    row = lambda q: gt.loc[q, ["answer", "evidence_photo_ids", "difficulty_tags"]].tolist()  # noqa: E731
    assert row("S01_Q01") == ["bag", "p_d", "moved_twice"]          # latest event before the ask wins
    assert row("S01_Q02") == ["kitchen shelf", "p_a;p_b", ""]        # +20 s window: 4:05 and 4:15, not 4:25
    assert row("S01_Q03") == ["yes", "p_d", "moved_twice"]           # yes/no: the gold place is in the question
    assert row("S01_Q04") == ["yes", "", ""]                         # yes/no state question
    assert row("S01_Q09") == ["open", "", ""]                        # open state question
    assert row("S01_Q05") == ["no", "", "person"]                    # Rafi had not come in yet
    assert row("S01_Q06")[0] == "yes" and "person" in row("S01_Q06")[2]
    assert row("S01_Q07") == ["kitchen table", "p_e", "long_gap;lookalike"]
    assert row("S01_Q08") == ["", "", ""]                            # never scripted: no correct answer
    assert gt.loc["S01_Q01", "query_time"] == 780.0


def test_person_present_tense_needs_no_leave_since_the_enter(tmp_path):
    paths = _write(tmp_path)
    paths.questions_csv("S01").write_text(PERSON_QUESTIONS)
    gt = build_ground_truth(_cfg(tmp_path)).set_index("question_id")["answer"]
    # Rafi: enter at 6 min, leave at 9 min
    assert gt["P_PRESENT_IN"] == "yes"      # "is ... here" at 7: entered, not left yet
    assert gt["P_PRESENT_LEFT"] == "no"     # "is ... here" at 10: left at 9
    assert gt["P_ANYONE_IN"] == "yes"
    assert gt["P_ANYONE_LEFT"] == "no"
    assert gt["P_NOBODY"] == "no"           # never scripted


def test_person_past_tense_needs_any_enter_before_the_ask(tmp_path):
    paths = _write(tmp_path)
    paths.questions_csv("S01").write_text(PERSON_QUESTIONS)
    gt = build_ground_truth(_cfg(tmp_path)).set_index("question_id")["answer"]
    assert gt["P_PAST_LEFT"] == "yes"       # "was ... here" at 12: entered at 6, even though they left
    assert gt["P_ANYONE_PAST"] == "yes"
    assert gt["P_PAST_BEFORE"] == "no"      # asked at 5, before the enter


def test_scene_questions_are_merged_with_their_retake(tmp_path):
    paths = _write(tmp_path)
    (paths.scene / "scene_g1").mkdir(parents=True)
    for name in ("scene_g1_01.jpg", "scene_g1_01_retake.jpg"):
        (paths.scene / "scene_g1" / name).write_bytes(b"x")
    paths.scene_questions.write_text("q_id,group,photo,question,answer\nscene_g1_Q01,scene_g1,scene_g1_01.jpg,What is this?,mug\n")
    gt = build_ground_truth(_cfg(tmp_path)).set_index("question_id")
    assert gt.loc["scene_g1_Q01", ["type", "session_id", "scene_photo", "retake_photo"]].tolist() == [
        "scene", "scene_g1", "scene_g1/scene_g1_01.jpg", "scene_g1/scene_g1_01_retake.jpg"]


def test_load_questions_exposes_no_answer_type_or_evidence(tmp_path):
    paths = _write(tmp_path)
    build_ground_truth(_cfg(tmp_path)).to_csv(paths.ground_truth, index=False)
    q = load_questions(paths.ground_truth)[0]
    assert [f.name for f in fields(Question)] == ["question_id", "source_id", "session_id", "query_time", "text",
                                                  "scene_photo", "retake_photo"]
    assert q == Question("S01_Q01", "S01_Q01", "S01", 780.0, "Where did I leave my keys?", "", "")
