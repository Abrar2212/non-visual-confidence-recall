"""Caption retrieval (TF-IDF or BM25, + keyword boost + recency), Recall@K / MRR and the tuning grid."""
from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from fydp.db import store
from fydp.db.store import Photo
from fydp.paths import Paths

_STOP = set("a an the my i me is are was were did do does have has had where what which who when how to of on in "
            "at it its this that and or for with you your put left leave last see saw seen find found".split())


@dataclass(frozen=True)
class RetrievalParams:
    """How photos are scored for a question."""

    method: str = "bm25"
    k: int = 2
    kw_boost: float = 0.5
    recency_w: float = 0.1
    recency_tau_min: float = 30.0


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, with a light plural strip."""
    toks = [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in _STOP]
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


def _bm25(docs: list[list[str]], query: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    lens = np.array([len(d) for d in docs], dtype=float)
    avg = lens.mean() or 1.0
    scores = np.zeros(len(docs))
    for term in sorted(set(query)):  # sorted: float sums must not depend on set order
        tf = np.array([d.count(term) for d in docs], dtype=float)
        df = int((tf > 0).sum())
        if df:
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens / avg))
    return scores


def _tfidf(docs: list[list[str]], query: list[str]) -> np.ndarray:
    if not any(docs):
        return np.zeros(len(docs))
    vec = TfidfVectorizer(analyzer=lambda toks: toks).fit(docs)
    return (vec.transform(docs) @ vec.transform([query]).T).toarray().ravel()


def text_scores(docs: list[list[str]], query: list[str], method: str) -> np.ndarray:
    """Similarity of each tokenised caption to the query."""
    if method == "bm25":
        return _bm25(docs, query)
    if method == "tfidf":
        return _tfidf(docs, query)
    raise ValueError(f"unknown retrieval method {method!r} (expected bm25 or tfidf)")


def rank(photos: list[Photo], question: str, ask_t: float, params: RetrievalParams) -> list[tuple[Photo, float]]:
    """Photos taken at or before `ask_t`, best first, with their scores."""
    cands = [p for p in photos if p.t <= ask_t]
    if not cands:
        return []
    query = tokenize(question)
    docs = [tokenize(p.caption) for p in cands]
    qset = set(query)
    kw = np.array([len(qset & set(d)) / len(qset) if qset else 0.0 for d in docs])
    age_min = np.array([(ask_t - p.t) / 60.0 for p in cands])
    total = (text_scores(docs, query, params.method) + params.kw_boost * kw
             + params.recency_w * np.exp(-age_min / params.recency_tau_min))
    order = sorted(range(len(cands)), key=lambda i: (-total[i], -cands[i].t, cands[i].photo_id))
    return [(cands[i], float(total[i])) for i in order]


def mentions(caption: str, subject: str | None) -> bool:
    """The caption names the subject (every non-stopword of it, plurals folded)."""
    words = set(tokenize(subject or ""))
    return bool(words) and words <= set(tokenize(caption))


def recall_at_k(ranked: list[list[str]], evidence: list[list[str]], k: int) -> float:
    """Share of questions with at least one evidence photo in the top k."""
    return float(np.mean([bool(set(r[:k]) & set(e)) for r, e in zip(ranked, evidence)]))


def mrr(ranked: list[list[str]], evidence: list[list[str]]) -> float:
    """Mean reciprocal rank of the first evidence photo (0 when absent)."""
    rr = [next((1.0 / (i + 1) for i, pid in enumerate(r) if pid in set(e)), 0.0) for r, e in zip(ranked, evidence)]
    return float(np.mean(rr))


def _score(questions: list, photos: dict, evidence: dict, params: RetrievalParams) -> dict[str, float]:
    ranked = [[p.photo_id for p, _ in rank(photos.get(q.session_id, []), q.text, q.query_time, params)]
              for q in questions]
    ev = [evidence[q.question_id] for q in questions]
    return {"recall_at_k": recall_at_k(ranked, ev, params.k), "mrr": mrr(ranked, ev), "n_questions": len(questions)}


def tune(cfg: dict) -> tuple[pd.DataFrame, RetrievalParams]:
    """Grid-search on retrieval.tune_sessions only; report the chosen setting on the held-out sessions."""
    paths, rc = Paths.from_config(cfg), cfg["retrieval"]
    con = store.connect(paths.db)
    try:
        evidence = store.load_evidence(con)
        photos = {sid: store.load_photos(con, sid) for sid in store.sessions(con)}
        questions = [q for q in store.load_questions(con) if not q.scene_photo and evidence.get(q.question_id)]
    finally:
        con.close()
    tune_q = [q for q in questions if q.session_id in rc["tune_sessions"]]
    held_q = [q for q in questions if q.session_id not in rc["tune_sessions"]]
    if not tune_q:
        raise ValueError(f"no questions with evidence in retrieval.tune_sessions {rc['tune_sessions']}: "
                         "run make_gt_from_script.py and p1_build_db.py first")
    g = rc["grid"]
    rows = []
    for method, kw_boost, recency_w, tau in itertools.product(g["method"], g["kw_boost"], g["recency_w"],
                                                              g["recency_tau_min"]):
        params = RetrievalParams(method, rc["k"], float(kw_boost), float(recency_w), float(tau))
        rows.append({**asdict(params), **_score(tune_q, photos, evidence, params)})
    table = pd.DataFrame(rows)
    best = table.sort_values(["recall_at_k", "mrr"], ascending=False, kind="stable").iloc[0]
    params = RetrievalParams(str(best.method), int(best.k), float(best.kw_boost), float(best.recency_w),
                             float(best.recency_tau_min))
    held = pd.DataFrame([
        {"split": "tune", "sessions": ";".join(sorted({q.session_id for q in tune_q})),
         **_score(tune_q, photos, evidence, params)},
        {"split": "held-out", "sessions": ";".join(sorted({q.session_id for q in held_q})),
         **(_score(held_q, photos, evidence, params) if held_q else {"recall_at_k": float("nan"), "mrr": float("nan"),
                                                                       "n_questions": 0})}])
    paths.phase(1).mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.retrieval_tuning, index=False)
    held.to_csv(paths.retrieval_heldout, index=False)
    paths.best_retrieval.write_text(json.dumps(asdict(params), indent=2), encoding="utf-8")
    return held, params


def load_params(cfg: dict) -> RetrievalParams:
    """Tuned settings from results/p1 if present, else the config defaults."""
    best = Paths.from_config(cfg).best_retrieval
    if best.exists():
        return RetrievalParams(**json.loads(best.read_text(encoding="utf-8")))
    rc = cfg["retrieval"]
    return RetrievalParams(rc["method"], rc["k"], rc["kw_boost"], rc["recency_w"], rc["recency_tau_min"])
