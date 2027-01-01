"""Phases 3 and 4: label answers, compare reliability classifiers vs baselines, then thresholds, decisions,
reliance numbers, CIs, ablations, figures and example replies.

Ground truth is joined here (above the reliability layer), after features are computed from answers alone.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from fydp.data.ground_truth import load_ground_truth
from fydp.decision.controller import LABELS, Decision, choose_thresholds, decide
from fydp.decision.responses import qualify_reason, spoken_reply
from fydp.evaluation import plots
from fydp.evaluation.ablations import run_ablations
from fydp.evaluation.matching import is_correct
from fydp.evaluation.metrics import aurc, auroc, bootstrap_ci, brier, confusion, ece, summary
from fydp.paths import Paths
from fydp.pipeline.answering import load_answers
from fydp.reliability.classifiers import make_classifiers
from fydp.reliability.cv import fit_calibrated, nested_oof, platt_oof
from fydp.reliability.features import FEATURES, build_feature_table

ROUTE_OF = {"location": "memory", "state": "memory", "person": "memory", "scene": "scene"}


def _names(cfg: dict) -> list[str]:
    return [m["name"] for m in cfg["models"]["answerers"]]


def _to_md(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table (no optional tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _feature_importance(est, X: np.ndarray, y: np.ndarray, seed: int) -> pd.DataFrame:
    """Permutation importance (Brier loss drop) for any fitted classifier pipeline."""
    imp = permutation_importance(est, X, y, scoring="neg_brier_score", n_repeats=10, random_state=seed)
    df = pd.DataFrame({"feature": FEATURES, "importance_mean": imp.importances_mean,
                       "importance_std": imp.importances_std})
    return df.sort_values("importance_mean", ascending=False, kind="stable").reset_index(drop=True)


def labelled_features(cfg: dict) -> pd.DataFrame:
    """Feature table of every answerer with ground truth (by source question) and `correct` joined on."""
    paths = Paths.from_config(cfg)
    df = build_feature_table({n: load_answers(paths.answers(n)) for n in _names(cfg)})
    gt = load_ground_truth(paths.ground_truth).set_index("question_id")
    for col in ("question", "type", "answer"):
        df["gold" if col == "answer" else col] = df["source_id"].map(gt[col])
    df["correct"] = [int(is_correct(a, g)) for a, g in zip(df["answer"], df["gold"])]
    return df


def answers_table(cfg: dict, name: str) -> pd.DataFrame:
    """One row per question: ground truth next to the initial and verify answers (for show_answers.py)."""
    df = labelled_features(cfg)
    df = df[df.model == name]
    i, v = df[df.stage == "initial"].set_index("question_id"), df[df.stage == "verify"].set_index("question_id")
    return pd.DataFrame({"type": i["type"], "question": i["question"], "gold": i["gold"], "initial": i["answer"],
                         "conf": i["self_conf"], "ok": i["correct"], "verify": v["answer"].reindex(i.index),
                         "ok_v": v["correct"].reindex(i.index)})


def run_reliability(cfg: dict) -> pd.DataFrame:
    """Phase 3: baselines + nested-CV classifiers per VLM; saves final_<vlm>.joblib for the best (Brier, then ECE)."""
    paths, rc, bins = Paths.from_config(cfg), cfg["reliability"], cfg["evaluation"]["ece_bins"]
    models = make_classifiers(cfg["seed"])
    feats = labelled_features(cfg)
    rows = []
    for name in _names(cfg):
        df = feats[feats.model == name].reset_index(drop=True)
        X, y, g = df[FEATURES].to_numpy(float), df["correct"].to_numpy(int), df["session_id"].to_numpy()
        oof = df[["question_id", "source_id", "session_id", "stage", "type", "answer", "gold", "correct"]].copy()
        oof["p_self_conf_raw"] = df["self_conf"]
        oof["p_self_conf_platt"] = platt_oof(df["self_conf"].to_numpy(float), y, g, rc["outer_folds"])
        oof["p_retrieval_platt"] = platt_oof(df["retrieval_score"].to_numpy(float), y, g, rc["outer_folds"])
        for clf in rc["classifiers"]:
            model, grid = models[clf]
            oof[f"p_{clf}"] = nested_oof(model, grid, X, y, g, rc["outer_folds"], rc["inner_folds"])
        mine = [{"answerer": name, "method": c.removeprefix("p_"), "baseline": c in ("p_self_conf_raw",
                 "p_self_conf_platt", "p_retrieval_platt"), **summary(oof[c].to_numpy(float), y, bins)}
                for c in oof.columns if c.startswith("p_")]
        best = min((r for r in mine if not r["baseline"]), key=lambda r: (r["brier"], r["ece"]))["method"]
        out = paths.p3(name)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "features.csv", index=False)
        oof.to_csv(out / "oof.csv", index=False)
        (out / "best.json").write_text(json.dumps({"classifier": best, "selected_by": "brier, then ece"}),
                                       encoding="utf-8")
        est, platt = fit_calibrated(*models[best], X, y, g, rc["inner_folds"])
        joblib.dump({"model": est, "platt": platt, "features": FEATURES, "means": df[FEATURES].mean().to_dict()},
                    paths.final_model(name))
        _feature_importance(est, X, y, cfg["seed"]).to_csv(paths.p3() / f"feature_importance_{name}.csv", index=False)
        rows += mine
    matrix = pd.DataFrame(rows)
    matrix.to_csv(paths.p3() / "metrics_matrix.csv", index=False)
    (paths.p3() / "metrics_matrix.md").write_text(_to_md(matrix), encoding="utf-8")
    initial = feats[feats.stage == "initial"]
    acc_by_type = initial.groupby(["model", "type"])["correct"].agg(["mean", "size"]).rename(
        columns={"mean": "accuracy", "size": "n"}).reset_index()
    acc_by_type.to_csv(paths.p3() / "accuracy_by_type.csv", index=False)
    (paths.p3() / "accuracy_by_type.md").write_text(_to_md(acc_by_type), encoding="utf-8")
    plots.accuracy_by_type_plot(acc_by_type, paths.p3() / "figures" / "accuracy_by_type.png")
    return matrix


def question_table(oof: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per question: group, P(correct) and correctness of the initial and (if stored) verify answers."""
    i, v = oof[oof.stage == "initial"].set_index("question_id"), oof[oof.stage == "verify"].set_index("question_id")
    p_v = v[col].reindex(i.index)
    return pd.DataFrame({"session_id": i["session_id"], "p_initial": i[col],
                         "p_verify": p_v.astype(object).where(p_v.notna(), None),
                         "c_initial": i["correct"].astype(bool),
                         "c_verify": v["correct"].reindex(i.index).fillna(0).astype(bool)})


def _choose(q: pd.DataFrame, cfg: dict):
    c = cfg["controller"]
    return choose_thresholds(q.p_initial.tolist(), q.p_verify.tolist(), q.c_initial.tolist(), q.c_verify.tolist(),
                             c["answer_precision"], c["qualify_precision"], c["grid_step"])


def cv_decisions(q: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Out-of-fold decisions: thresholds chosen on the other groups, replayed on the held-out ones."""
    rows = []
    for fold, (train, test) in enumerate(GroupKFold(cfg["reliability"]["outer_folds"]).split(q, groups=q.session_id)):
        th, _ = _choose(q.iloc[train], cfg)
        for qid, r in q.iloc[test].iterrows():
            d = decide(r.p_initial, th, None if r.p_verify is None else (lambda: r.p_verify))
            rows.append({"question_id": qid, "fold": fold, "tau_A": th.answer, "tau_Q": th.qualify,
                         "label": d.label, "action": d.action, "stage": d.stage, "p": d.p,
                         "verified": d.verified, "c_initial": bool(r.c_initial), "c_verify": bool(r.c_verify),
                         "correct": bool(r.c_verify if d.stage == "verify" else r.c_initial)})
    return pd.DataFrame(rows).sort_values("question_id", kind="stable").reset_index(drop=True)


def decision_matrix(dec: pd.DataFrame) -> pd.DataFrame:
    """Correct / wrong counts behind each controller outcome (all six outcomes always listed)."""
    rows = [{"label": lab, "correct": int(((dec.label == lab) & dec.correct).sum()),
             "wrong": int(((dec.label == lab) & ~dec.correct).sum())} for lab in LABELS]
    out = pd.DataFrame(rows)
    out["total"] = out.correct + out.wrong
    return out


def reliance(dec: pd.DataFrame) -> dict[str, float]:
    """RQ2 headline numbers: confident errors before/after, coverage, withheld-correct, precision, VERIFY effect."""
    answered, qualified, abstained = dec.action == "ANSWER", dec.action == "QUALIFY", dec.action == "ABSTAIN"
    prec = lambda m: float(dec.correct[m].mean()) if m.any() else float("nan")  # noqa: E731
    return {"n": len(dec),
            "confident_error_always_answer": float((~dec.c_initial).mean()),
            "confident_error_system": float((answered & ~dec.correct).mean()),
            "coverage": float((answered | qualified).mean()),
            "withheld_correct": float((abstained & dec.correct).mean()),
            "answer_precision": prec(answered), "qualify_precision": prec(qualified),
            "verify_rate": float(dec.verified.mean()),
            "verify_fixed": int((dec.verified & ~dec.c_initial & dec.c_verify).sum()),
            "verify_broke": int((dec.verified & dec.c_initial & ~dec.c_verify).sum())}


def _examples(dec: pd.DataFrame, feats: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    rows = []
    by = feats.set_index(["question_id", "stage"])
    for r in dec.head(n).itertuples():
        f = by.loc[(r.question_id, r.stage)]
        d = Decision(r.action, r.stage, r.p, r.verified)
        memory = f["type"] != "scene"
        minutes = float(np.expm1(f["freshness"])) if memory else None
        rows.append({"question_id": r.question_id, "question": f["question"], "decision": r.label,
                     "correct": r.correct, "reply": spoken_reply(d, f["answer"], f["question"], memory, minutes,
                                                                 qualify_reason(f[FEATURES].to_dict()))})
    return pd.DataFrame(rows)


def run_evaluation(cfg: dict) -> pd.DataFrame:
    """Phase 4 per answerer: thresholds, OOF decisions, reliance, bootstrap CIs, ablations, figures, examples."""
    paths, ev = Paths.from_config(cfg), cfg["evaluation"]
    gt = load_ground_truth(paths.ground_truth).set_index("question_id")
    rows = []
    router_true: list[str] = []
    router_pred: list[str] = []
    for name in _names(cfg):
        best = json.loads((paths.p3(name) / "best.json").read_text(encoding="utf-8"))["classifier"]
        oof = pd.read_csv(paths.p3(name) / "oof.csv", keep_default_na=False)
        feats = pd.read_csv(paths.p3(name) / "features.csv", keep_default_na=False)
        out = paths.p4(name)
        out.mkdir(parents=True, exist_ok=True)

        q = question_table(oof, f"p_{best}")
        th, tuning = _choose(q, cfg)  # all data: the thresholds the live demo uses
        (out / "thresholds.json").write_text(json.dumps({"classifier": best, "tau_A": th.answer, "tau_Q": th.qualify},
                                                        indent=2), encoding="utf-8")
        pd.DataFrame(tuning).to_csv(out / "threshold_tuning.csv", index=False)
        dec = cv_decisions(q, cfg)
        dec.to_csv(out / "decisions.csv", index=False)
        matrix = decision_matrix(dec)
        matrix.to_csv(out / "decision_matrix.csv", index=False)
        (out / "decision_matrix.md").write_text(_to_md(matrix), encoding="utf-8")
        _examples(dec, feats).to_csv(out / "example_responses.csv", index=False)

        p, y = oof[f"p_{best}"].to_numpy(float), oof["correct"].to_numpy(int)
        pd.DataFrame([{"metric": m.__name__, "value": m(p, y),
                       **dict(zip(("lo", "hi"), bootstrap_ci(p, y, m, ev["bootstrap"], cfg["seed"])))}
                      for m in (ece, brier, auroc, aurc)]).to_csv(out / "bootstrap.csv", index=False)
        abl = run_ablations(feats, best, cfg)
        abl.to_csv(out / "ablations.csv", index=False)
        (out / "ablations.md").write_text(_to_md(abl), encoding="utf-8")

        conf = confusion(p, y)
        curves = {f"{best} (calibrated)": (p, y), "self-confidence (raw)": (oof["p_self_conf_raw"].to_numpy(float), y)}
        plots.reliability_diagram(curves, ev["ece_bins"], out / "figures" / "reliability.png")
        plots.risk_coverage_plot(curves, out / "figures" / "risk_coverage.png")
        plots.ablation_plot(abl, out / "figures" / "ablations.png")
        plots.decision_plot(matrix, out / "figures" / "decisions.png")
        plots.confusion_matrix_plot(conf["tp"], conf["fp"], conf["tn"], conf["fn"],
                                    f"{name} ({best})", out / "figures" / f"confusion_{name}.png")

        recs = load_answers(paths.answers(name))
        r_true = [ROUTE_OF[gt.loc[r["source_id"], "type"]] for r in recs]
        r_pred = [r["route"] for r in recs]
        if not router_true:
            router_true, router_pred = r_true, r_pred
        router_ok = [p_ == t_ for p_, t_ in zip(r_pred, r_true)]
        rows.append({"answerer": name, "classifier": best, "tau_A": th.answer, "tau_Q": th.qualify,
                     **reliance(dec), "router_accuracy": float(np.mean(router_ok)), **conf})
    table = pd.DataFrame(rows)
    table.to_csv(paths.p4() / "summary.csv", index=False)
    (paths.p4() / "reliance.md").write_text(_to_md(table), encoding="utf-8")
    if router_true:
        plots.router_confusion_plot(router_true, router_pred, paths.p4() / "figures" / "router_confusion.png")
    return table
