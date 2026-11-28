"""No reliability feature may read ground truth or evidence ids."""
import inspect

from fydp.data.ground_truth import Question
from fydp.db.store import Photo
from fydp.models.base import VLMClient
from fydp.pipeline.answering import initial_stage, verify_stage
from fydp.reliability import features
from fydp.reliability.features import FEATURES, build_feature_table, stage_features

GT_KEYS = {"gt_answer", "evidence_ids", "evidence", "event_t", "tags", "object", "qtype", "correct"}


class FakeClient(VLMClient):
    name = "fake"

    def chat(self, prompt, image_paths):
        return '{"answer": "sofa", "confidence": 0.7}'


def _record() -> dict:
    q = Question("q1", "s01", 600.0, "Where are my keys?")
    retrieved = [(Photo(f"p{i}", "s01", 100.0 * i, "unused.jpg", quality=0.5 + 0.1 * i), 1.0 - 0.1 * i)
                 for i in range(4)]
    client = FakeClient()
    return verify_stage(client, q, initial_stage(client, q, retrieved, k=2, n_reask=2), retrieved)


def _keys(obj) -> set:
    if isinstance(obj, dict):
        return set(obj) | set().union(*(_keys(v) for v in obj.values()))
    if isinstance(obj, list):
        return set().union(*(_keys(v) for v in obj)) if obj else set()
    return set()


def test_answer_records_carry_no_ground_truth():
    assert not _keys(_record()) & GT_KEYS


def test_features_do_not_change_when_ground_truth_is_added():
    rec = _record()
    poisoned = {**rec, "gt_answer": "desk", "evidence_ids": "p1;p2", "correct": 1, "tags": "moved", "qtype": "where"}
    for stage in ("initial", "verify"):
        assert stage_features(rec, stage) == stage_features(poisoned, stage)


def test_feature_table_has_exactly_the_ten_features():
    df = build_feature_table([_record()])
    assert len(FEATURES) == 10
    assert list(df.columns) == ["qid", "session_id", "stage", "answer", *FEATURES]
    assert not set(df.columns) & GT_KEYS


def test_feature_code_never_touches_ground_truth():
    src = inspect.getsource(features)
    for word in ("gt_answer", "evidence", "ground_truth", "load_ground_truth", "synthetic_truth", "fydp.data",
                 "fydp.evaluation"):
        assert word not in src, word
