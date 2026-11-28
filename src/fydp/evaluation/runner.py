"""Phases 3 and 4: label answers, compare reliability classifiers, then thresholds, decisions, CIs, ablations, plots.

Ground truth is joined here (above the reliability layer), after features are computed from answers alone.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fydp.data.ground_truth import load_ground_truth
from fydp.decision.controller import LABELS, Thresholds, decide, search_thresholds, utility
from fydp.evaluation import plots
from fydp.evaluation.ablations import run_ablations
from fydp.evaluation.matching import is_correct
from fydp.evaluation.metrics import aurc, auroc, bootstrap_ci, brier, confusion, ece, summary
from fydp.paths import Paths
from fydp.pipeline.answering import load_answers
from fydp.reliability.classifiers import make_classifiers
from fydp.reliability.cv import fit_calibrated, nested_oof
from fydp.reliability.features import FEATURES, build_feature_table


def labelled_features(paths: Paths, name: str) -> pd.DataFrame:
    """Feature table of one answerer with ground truth and `correct` (0/1) joined on."""
    df = build_feature_table(load_answers(paths.answers(name)))
    gt = load_ground_truth(paths.ground_truth).set_index("qid")
    for col in ("question", "qtype", "gt_answer"):
        df[col] = df["qid"].map(gt[col])
    df["correct"] = [int(is_correct(a, g, t)) for a, g, t in zip(df["answer"], df["gt_answer"], df["qtype"])]
    return df


def answers_table(cfg: dict, name: str) -> pd.DataFrame:
    """One row per question: ground truth next to the initial and verify answers (for show_answers.py)."""
    df = labelled_features(Paths.from_config(cfg), name)
    i, v = df[df.stage == "initial"].set_index("qid"), df[df.stage == "verify"].set_index("qid")
    return pd.DataFrame({"question": i["question"], "gt": i["gt_answer"], "initial": i["answer"],
                         "conf": i["self_conf"], "ok": i["correct"], "verify": v["answer"], "ok_v": v["correct"]})


def run_reliability(cfg: dict) -> pd.DataFrame:
    """Phase 3: nested-CV P(correct) for every classifier and answerer; saves the best calibrated model."""
    paths, rc, bins = Paths.from_config(cfg), cfg["reliability"], cfg["evaluation"]["ece_bins"]
    models = make_classifiers(cfg["seed"])
    rows = []
    for spec in cfg["models"]["answerers"]:
        name = spec["name"]
        df = labelled_features(paths, name)
        X, y, g = df[FEATURES].to_numpy(float), df["correct"].to_numpy(int), df["session_id"].to_numpy()
        oof = df[["qid", "session_id", "stage", "answer", "gt_answer", "qtype", "correct"]].copy()
        oof["p_self_conf"] = df["self_conf"]  # baseline: the model's own confidence, uncalibrated
        mine = [{"answerer": name, "classifier": "self_conf", **summary(df["self_conf"].to_numpy(), y, bins)}]
        for clf in rc["classifiers"]:
            model, grid = models[clf]
            oof[f"p_{clf}"] = nested_oof(model, grid, X, y, g, rc["outer_folds"], rc["inner_folds"])
            mine.append({"answerer": name, "classifier": clf, **summary(oof[f"p_{clf}"].to_numpy(), y, bins)})
        best = min(mine[1:], key=lambda r: r["brier"])["classifier"]
        out = paths.p3(name)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "features.csv", index=False)
        oof.to_csv(out / "oof.csv", index=False)
        (out / "best.json").write_text(json.dumps({"classifier": best, "selected_by": "brier"}), encoding="utf-8")
        est, platt = fit_calibrated(*models[best], X, y, g, rc["inner_folds"])
        joblib.dump({"model": est, "platt": platt, "features": FEATURES}, out / "final_model.joblib")
        rows += mine
    matrix = pd.DataFrame(rows)
    matrix.to_csv(paths.p3() / "metrics_matrix.csv", index=False)
    return matrix


def question_table(oof: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per question: session, P(correct) and correctness of the initial and verify answers."""
    i, v = oof[oof.stage == "initial"].set_index("qid"), oof[oof.stage == "verify"].set_index("qid")
    return pd.DataFrame({"session_id": i["session_id"], "p_initial": i[col], "p_verify": v[col].reindex(i.index),
                         "c_initial": i["correct"].astype(bool), "c_verify": v["correct"].reindex(i.index).astype(bool)})


def _search(q: pd.DataFrame, cfg: dict) -> Thresholds:
    c = cfg["controller"]
    return search_thresholds(q.p_initial.tolist(), q.p_verify.tolist(), q.c_initial.tolist(), q.c_verify.tolist(),
                             c["utility"], c["grid_step"])[0]


def cv_decisions(q: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Out-of-fold controller decisions: thresholds tuned on other sessions, applied to held-out ones."""
    rows = []
    for fold, (train, test) in enumerate(GroupKFold(cfg["reliability"]["outer_folds"]).split(q, groups=q.session_id)):
        th = _search(q.iloc[train], cfg)
        for qid, r in q.iloc[test].iterrows():
            d = decide(r.p_initial, th, lambda: r.p_verify)
            correct = r.c_verify if d.stage == "verify" else r.c_initial
            rows.append({"qid": qid, "fold": fold, "label": d.label, "action": d.action, "p": d.p,
                         "correct": bool(correct), "utility": utility(d, r.c_initial, r.c_verify, cfg["controller"]["utility"])})
    return pd.DataFrame(rows).sort_values("qid", kind="stable").reset_index(drop=True)


def decision_matrix(dec: pd.DataFrame) -> pd.DataFrame:
    """Correct / wrong counts behind each controller outcome (all six outcomes always listed)."""
    rows = [{"label": lab, "correct": int(((dec.label == lab) & dec.correct).sum()),
             "wrong": int(((dec.label == lab) & ~dec.correct).sum())} for lab in LABELS]
    out = pd.DataFrame(rows)
    out["total"] = out.correct + out.wrong
    return out


def run_evaluation(cfg: dict) -> pd.DataFrame:
    """Phase 4 for every answerer: thresholds, OOF decisions, bootstrap CIs, ablations and figures."""
    paths, ev = Paths.from_config(cfg), cfg["evaluation"]
    u = cfg["controller"]["utility"]
    rows = []
    for spec in cfg["models"]["answerers"]:
        name = spec["name"]
        best = json.loads((paths.p3(name) / "best.json").read_text(encoding="utf-8"))["classifier"]
        oof = pd.read_csv(paths.p3(name) / "oof.csv", keep_default_na=False)
        feats = pd.read_csv(paths.p3(name) / "features.csv", keep_default_na=False)
        out = paths.p4(name)
        out.mkdir(parents=True, exist_ok=True)

        q = question_table(oof, f"p_{best}")
        th = _search(q, cfg)  # all data: the thresholds the live demo uses
        (out / "thresholds.json").write_text(json.dumps({"classifier": best, **th.__dict__}, indent=2), encoding="utf-8")
        dec = cv_decisions(q, cfg)
        dec.to_csv(out / "decisions.csv", index=False)
        matrix = decision_matrix(dec)
        matrix.to_csv(out / "decision_matrix.csv", index=False)

        p, y = oof[f"p_{best}"].to_numpy(float), oof["correct"].to_numpy(int)
        boot = pd.DataFrame([{"metric": m.__name__, "value": m(p, y),
                              **dict(zip(("lo", "hi"), bootstrap_ci(p, y, m, ev["bootstrap"], cfg["seed"])))}
                             for m in (ece, brier, auroc, aurc)])
        boot.to_csv(out / "bootstrap.csv", index=False)
        abl = run_ablations(feats, best, cfg)
        abl.to_csv(out / "ablations.csv", index=False)

        curves = {f"{best} (calibrated)": (p, y), "self_conf (raw)": (oof["p_self_conf"].to_numpy(float), y)}
        plots.reliability_diagram(curves, ev["ece_bins"], out / "figures" / "reliability.png")
        plots.risk_coverage_plot(curves, out / "figures" / "risk_coverage.png")
        plots.ablation_plot(abl, out / "figures" / "ablations.png")
        plots.decision_plot(matrix, out / "figures" / "decisions.png")

        covered = dec.action != "ABSTAIN"
        always = np.where(q.c_initial, u["answer_correct"], u["answer_wrong"]).mean()
        rows.append({"answerer": name, "classifier": best, "utility": dec.utility.mean(),
                     "always_answer_utility": float(always), "coverage": float(covered.mean()),
                     "selective_accuracy": float(dec.correct[covered].mean()) if covered.any() else float("nan"),
                     "verify_rate": float(dec.label.str.startswith("VERIFY").mean()),
                     **{f"th_{k}": v for k, v in th.__dict__.items()}, **confusion(p, y)})
    table = pd.DataFrame(rows)
    table.to_csv(paths.p4() / "summary.csv", index=False)
    return table
