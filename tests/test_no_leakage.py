"""No reliability feature may read ground truth or evidence ids; self-confidence is not a feature."""
import inspect
import math

from fydp.db.store import Photo, Question
from fydp.models.base import VLMClient
from fydp.memory.retrieval import mentions
from fydp.pipeline.answering import run_calls, verify_photos
from fydp.reliability import features
from fydp.reliability.features import FEATURES, build_feature_table, stage_features

GT_KEYS = {"answer_gold", "gold", "evidence_photo_ids", "difficulty_tags", "type", "correct"}
A = {"n_reask": 2, "perphoto_cap": 2}


class FakeClient(VLMClient):
    name = "fake"

    def chat(self, prompt, image_paths):
        return '{"answer": "on the sofa", "visible": "partial", "directness": 1, "evidence_photo": "P2", "confidence": 0.7}'


def _photos(n: int = 6) -> list[tuple[Photo, float]]:
    captions = ["keys on sofa"] * (n - 1) + ["a sofa"]  # the newest photo does not show the keys
    return [(Photo(f"p{i}", "S01", 60.0 * i, "unused.jpg", quality=0.5, image_quality=0.1 * i, caption=captions[i]),
             2.0 - 0.3 * i) for i in range(n)]


def _record() -> dict:
    q = Question("q1", "q1", "S01", 600.0, "Where are my keys?")
    ranked = _photos()
    initial = run_calls(FakeClient(), q, ranked[:2], True, A)
    return {"question_id": "q1", "source_id": "q1", "session_id": "S01", "query_time": 600.0, "route": "memory",
            "initial": initial, "verify": run_calls(FakeClient(), q, verify_photos(ranked, initial, 2, 4, "keys"), True, A)}


def _keys(obj) -> set:
    if isinstance(obj, dict):
        return set(obj) | set().union(*(_keys(v) for v in obj.values()))
    if isinstance(obj, list):
        return set().union(*(_keys(v) for v in obj)) if obj else set()
    return set()


def test_memory_stage_makes_five_calls_worth_of_answers():
    s = _record()["initial"]
    assert len(s["photos"]) == 2 and len(s["reasks"]) == 2 and len(s["per_photo"]) == 2


def test_memory_verify_adds_newer_photos_naming_the_object_and_top_2k():
    rec = _record()
    # evidence = P2 = p1 (t = 60); outside the top 4, p4 names the keys, p5 ("a sofa") does not
    assert [p["photo_id"] for p in rec["verify"]["photos"]] == ["p4", "p0", "p1", "p2", "p3"]


def test_verify_without_a_known_subject_uses_only_top_2k():
    ranked = _photos()
    stage = {"photos": [{"photo_id": "p0", "t": 0.0}], "joint": {"evidence_photo": "p0"}}
    assert [p.photo_id for p, _ in verify_photos(ranked, stage, 2, 4, None)] == ["p0", "p1", "p2", "p3"]


def test_mentions_ignores_stopwords_and_plurals():
    assert mentions("a photo of the desk with keys", "the key")
    assert not mentions("a photo of the desk with a key ring holder", "phone")
    assert not mentions("keys on the desk", None)


def test_features_follow_the_definitions():
    f = stage_features(_record(), "initial", ["sofa", "desk"])
    assert f["image_quality"] == 0.1                       # of the evidence photo P2 = p1
    assert (f["visibility"], f["directness"], f["is_memory"]) == (0.5, 1.0, 1.0)
    assert f["retrieval_score"] == 2.0 and math.isclose(f["retrieval_margin"], 0.3)
    assert math.isclose(f["freshness"], math.log1p(9.0))   # (600 - 60) s = 9 min
    assert (f["consistency"], f["conflict"], f["model_agreement"]) == (1.0, 0.0, 0.5)


def test_answer_records_carry_no_ground_truth():
    assert not _keys(_record()) & GT_KEYS


def test_features_do_not_change_when_ground_truth_is_added():
    rec = _record()
    poisoned = {**rec, "gold": "desk", "evidence_photo_ids": "p1;p2", "correct": 1, "type": "location"}
    for stage in ("initial", "verify"):
        assert stage_features(rec, stage, []) == stage_features(poisoned, stage, [])


def test_self_confidence_is_a_baseline_column_not_a_feature():
    df = build_feature_table({"a": [_record()], "b": [_record()]})
    assert len(FEATURES) == 10 and "self_conf" not in FEATURES and "confidence" not in FEATURES
    assert df["self_conf"].eq(0.7).all() and df["model_agreement"].eq(1.0).all()


def test_feature_code_never_touches_ground_truth():
    src = inspect.getsource(features)
    for word in ("gold", "evidence_photo_ids", "ground_truth", "synthetic_truth", "fydp.data"):
        assert word not in src, word
    assert '"confidence"' not in inspect.getsource(stage_features)  # self-confidence never feeds a feature
