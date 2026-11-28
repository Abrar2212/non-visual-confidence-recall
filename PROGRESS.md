# PROGRESS.md: work done on the FYDP v2 codebase so far

Last updated: 2026-11-29. Status: **code complete for synthetic data; waiting for real recordings (Dec 1–5).**
Code is on GitHub (private repo, `main`); see section 6.

---

## 1. Summary

- The repo started empty (only a README). The `fydp_v2` code that `RESTRUCTURE.md` describes was never
  in it, so the whole package was **built from scratch** in the target layout (`src/fydp/`, thin
  `scripts/`, one config system, tests).
- The code was then **aligned with the team's `CLAUDE.md` §3/§5** (the 10 features, VLM JSON fields,
  call pattern, VERIFY flow, threshold rule, data formats, models) and with `Project.md` (research questions, spoken wording).
- The full pipeline (capture → ground truth → memory.db → retrieval → 3 VLMs → reliability →
  decisions → report tables/figures → live demo) **runs end to end on synthetic data with mock models**.
  **119 tests pass.**
- Nothing has run on real photos, real VLMs (Ollama), the IP camera or Colab yet.

---

## 2. What was done, step by step

### Step 1: Restructure (RESTRUCTURE.md), branch `restructure`, merged into local `main`

| Commit | What |
|---|---|
| `0ff374a` | `pyproject.toml` (installable `fydp`, `pip install -e .`), requirements, `.gitignore` |
| `8f72358` | `configs/base.yaml` + device files (`pc`, `colab`, `demo_laptop`, `synthetic`), `config.py` (extends + deep merge), `paths.py` |
| `d9f36e0` | `db/schema.py`, `db/store.py`: the only SQLite access point, `journal_mode=DELETE` |
| `4e28df9` | `models/`: VLM interface, single prompt source, Ollama/vLLM client, mock models (no cloud clients) |
| `a5ba9bb` | `data/`: capture, quality, augmentation, ground truth, VizWiz SFT, synthetic data |
| `1d4fbea` | `memory/`: ingest (dedup, quality, evidence repair, captions) and retrieval (TF-IDF/BM25, Recall@K, MRR, grid) |
| `6dbe593` | `reliability/`: features, 5 classifiers, Platt scaling, nested GroupKFold |
| `cbfb83f` | `decision/`: controller and spoken replies |
| `cb7b6a5` | `pipeline/`: router (incl. off-topic), frame gate, answering stages, live turn; `speech/` |
| `b315100` | `evaluation/`: matching, metrics, ablations, plots, phase 3/4 runners |
| `ca0119d` | thin `scripts/`; `run_synthetic.py` replaces `run_demo.sh` (works on Windows) |
| `cf799ee` | tests, incl. a no-leakage test, an import-direction test and a synthetic end-to-end test against `golden_results/` |
| `bc81e53`, `ce7eb54` | notebooks, README |

Tags: `pre-restructure` (empty start), `v2-structured` (after the merge, `7464089`).

### Step 2: Review against `Project.md`

The first version did not match the research design in several places: wrong feature list,
self-confidence used as a feature, VERIFY without new evidence, made-up utility thresholds instead of
precision targets, no confident-error / withheld-correct numbers, weak RQ1 baseline, ablation groups
that could not answer RQ3, 8B models instead of the 4B ones, and tuning on evaluation data in two places.
All of these were fixed in step 3 (one remains, see 4.12).

### Step 3: Align with the team `CLAUDE.md`, branch `claude-md-spec` (not merged yet)

| Area | Now (per `CLAUDE.md` §3/§5) |
|---|---|
| VLM reply | JSON `{answer, visible, directness, confidence}` + `evidence_photo` for memory questions; `"not visible"` never correct |
| 10 features | image_quality, visibility, directness, retrieval_score, retrieval_margin, freshness, conflict, consistency, model_agreement, is_memory. Self-confidence is **only a baseline** |
| Calls per stage | memory: K = 2 joint + 2 re-asks + 2 per-photo = 5; scene: 1 + 2 re-asks = 3 |
| VERIFY | once, same VLM, new evidence: memory = top-2K + newer matching photos after the evidence photo; scene = recorded `<id>_retake.jpg` (live: fresh `--ipcam` photo) |
| Thresholds | lowest τA with ANSWER precision ≥ 0.90, lowest τQ with QUALIFY precision ≥ 0.60; chosen on other sessions (out of fold) |
| Matching | yes/no, all gold words (+ `_SYNONYMS`), or fuzzy ≥ 0.85; one rule for grading and for features |
| Classifiers | logreg, RF, GB, SVM (RBF), MLP; GridSearchCV on Brier; Platt on inner held-out scores; best = Brier, then ECE; `final_<vlm>.joblib` |
| Baselines (RQ1) | raw self-confidence, Platt-calibrated self-confidence, Platt-calibrated top-1 retrieval score |
| Phase 4 (RQ2) | confident errors (always-answer vs system), coverage, withheld-correct, ANSWER/QUALIFY precision, verify rate, wrong answers VERIFY fixed/broke, router accuracy |
| Ablations (RQ3) | each group removed (`image`, `memory`, `retrieval`, `model`, `route`) + image-only |
| Models | `qwen3vl_4b` (also captioner), `qwen3vl_ft`, `gemma3_4b`, all through Ollama |
| Data | Drive layout `photos/ scene/ scripts_sessions/ vizwiz/`; script format `t_min,event,object,value,note` with clock line; question types location/state/person/scene; auto tags moved_twice, long_gap, lookalike, dark, person; augmented scene copies (blur/dark/half-framed) with retake = clear original |
| Spoken replies | "Your keys are in the bag, last seen 5 minutes ago." / "Probably on the desk, but the photo was blurry or dark. Check by touch." / "Hold the phone steady and move a bit closer." / "I can't tell reliably. Please ask someone." / fixed off-topic reply |
| Phase 2 | resumable after a Colab disconnect; `--limit`, `--skip-verify`, `--fresh` |
| Fine-tune notebook | `unsloth/Qwen3-VL-4B-Instruct`, 4-bit, LoRA r=16/α=16, language layers; 50-example / 20-step dry run; checkpoints to Drive every 100 steps; GGUF + mmproj → Ollama |
| Colab notebook | Drive mount, Ollama, `memory.db` copied local, results copied back hourly |

Commits: `f847499` (team CLAUDE.md + Project.md), `9197275` (pipeline), `93e486c` (notebooks, README),
`342a3c7` (CLAUDE.md §7 code map, task queue and commands updated to the new layout).

### Step 4: Team decisions on the open choices (section 4)

Implemented decisions 2, 5, 11 and 12 (object-word match for VERIFY's newer photos, present/past tense
person questions, off-topic keywords first, retrieval tuned on S01 with held-out Recall@2/MRR).
Synthetic data and `golden_results/` regenerated; 119 tests pass. Commit `cc24750`.

### Step 5: Merged and pushed

`claude-md-spec` merged into `main` (`aeaf04d`) and pushed to GitHub with tags `pre-restructure` and
`v2-structured`. The GitHub repo is private.

### Step 6: `requirements-lock.txt`

Made from a clean venv (Python 3.13.7, Windows; no Python 3.11 on this PC) with the project, `requirements.txt`
and `requirements-models.txt` installed. All 119 tests pass inside that venv. Notes:
- An unpinned fresh install pulls scikit-learn 1.9 / numpy 2.5 / pandas 3.1. Those pass the unit tests but
  change which classifier wins on synthetic data, so the e2e test fails. The lock therefore pins the core
  libraries to the versions the code was tested with (scikit-learn 1.8.0, pandas 2.3.3, scipy 1.17.0).
- numpy 2.4.0 (the installed version) is yanked upstream, so the lock uses 2.4.6; all tests still pass.
- `pywin32`, `pypiwin32` and `comtypes` (from pyttsx3) are marked Windows-only so Colab can install the lock.
- Not tried yet on Python 3.11 or on Colab.
- Commit `db50e4f`.

### Step 7: Real-Ollama smoke test, NOT RUN (deferred)

Ollama is not installed on this PC (Intel Arc A750, so it would run on the CPU), and the team chose to skip it
for now. Ready to run on the work PC or Colab once `ollama list` shows `qwen3-vl:4b-instruct` and `gemma3:4b`:

```bash
python scripts/run_synthetic.py                                                    # demo_data + memory.db
python scripts/p2_run_models.py --config configs/synthetic_ollama.yaml --limit 5 --skip-verify
python scripts/show_answers.py --config configs/synthetic_ollama.yaml --limit 5   # check visible/directness/confidence
```

What to look for: every joint answer should be short text (not a whole JSON blob or a paragraph), and
visible/directness/confidence should not all be 0.5. That pattern means the reply was not JSON and the
parser fell back to defaults. `--limit 5` covers the first 5 questions, which are S01 memory questions;
add a scene question with `scripts/demo.py --config configs/synthetic_ollama.yaml --qid scene_g1_Q01 --no-speak --no-agreement`
(that needs phases 3–4 run with these models first). If Ollama is not running, the client now stops
with "cannot reach http://localhost:11434/v1 ... is Ollama running?" and no traceback to decode.

---

## 3. Current state

**Check it yourself (no GPU, no network):**

```bash
pip install -e .
python scripts/run_synthetic.py     # SYNTHETIC DEMO DATA -> demo_data/, demo_results/ (~4 min)
pytest -q                           # 119 tests, ~4 min
python scripts/demo.py --config configs/synthetic.yaml --qid S01_Q03 --no-speak
```

**Synthetic sanity check.** These are SYNTHETIC DEMO DATA numbers: never put them in the report.

- Calibrated classifiers beat self-confidence (base mock: Brier about 0.05 vs about 0.12 for Platt-calibrated self-confidence).
- Base mock: confident errors 55% (always answer) → 9% (system) while answering 84% of questions.
- VERIFY fixed 48 wrong first answers and broke 3 (base mock).
- Router accuracy 100% on the synthetic questions.
- Retrieval (tuned on S01): Recall@2 0.44 on S01, 0.33 held out on S02–S05. The mock captions drop objects
  on purpose, so this says nothing about the real target (Recall@2 ≥ 0.8).
- QUALIFY never fires for 2 of 3 mocks (their p clusters near 0 and 1), and removing memory features
  barely matters, because the mocks' errors come mostly from image quality. Both are artefacts of the
  mocks, not research results.

---

## 4. Choices made where CLAUDE.md is silent: team decisions (2026-11-29)

**Accepted as built:**

1. **conflict:** a per-photo "not visible" is not a disagreement; two "not visible" answers count as agreeing.
3. **Threshold search:** τA first with no QUALIFY band, then τQ below τA. If nothing reaches 90%, the system never gives ANSWER.
4. **image_quality** = sharpness percentile (vs all memory photos) × exposure × (1 − clipping).
6. **`scene_questions.csv` format:** `q_id,group,photo,question,answer`.
7. **Script clock line:** `# 2026-12-01 10:00:00`. Photo times are aligned through `session.json` written by
   `p1_capture.py`. Scripts and questions must use the same object word ("keys" in both).
8. **VizWiz target:** visible = clear / not visible and directness = 1 / 0, by answerability.
9. **Augmentation:** half of the scene photos get one degraded copy each (about 30 extra questions).
10. **Demo `--no-agreement`:** model_agreement is replaced by its training mean.

**Changed by the team, now implemented:**

2. **Memory VERIFY "newer matching photos":** the caption must name the question's object, taken from the
   session script's object vocabulary (stopwords ignored, plurals folded). Still at most 4
   (`answering.verify_newer_cap`), newest first. If the question names no scripted object, VERIFY uses the top-2K only.
5. **Yes/no ground truth:** a state/location yes/no question is "yes" when the scripted value is in the question. Person questions:
   - **present tense** ("Is Rafi here?", "Is anyone with me?") = a `person_enter` before the ask time and no
     `person_leave` between that enter and the ask time;
   - **past tense** ("Was Rafi here?", "Did Rafi come in?") = any `person_enter` before the ask time.
   - "anyone/someone" = any scripted person. Tests for both tenses are in `tests/test_ground_truth.py`.
11. **Router:** off-topic keywords are checked first: weather, time, date, news, "tell me about", "who is", "explain".
    "this", "label", "light on/off" → scene; "was/were/did", "with me", "anyone", "is X here" → memory.
    Side effect to know: "Who is with me?" and "Is the milk past its date?" now count as off-topic.
12. **Retrieval tuning** runs on `retrieval.tune_sessions: [S01]` only. The chosen setting's Recall@2/MRR on
    S02–S05 is written to `results/p1/retrieval_heldout.csv` (and printed by `p1_tune_retrieval.py`).

---

## 5. Not done yet / next steps

| Item | When (8-week plan) |
|---|---|
| Record S01–S05, 60 scene photos + retakes, write scripts and question files | Week 1 (Dec 1–5) |
| Run `make_gt_from_script.py`, `p1_build_db.py --augment`, `p1_tune_retrieval.py` on real data; check Recall@2 ≥ 0.8 | Week 2 |
| Install Ollama (work PC, demo laptop, Colab) and run the step 7 smoke test with `configs/synthetic_ollama.yaml` | Week 0 (overdue) |
| First real VLM calls: check all 3 models return the JSON fields (`p2_run_models.py --limit 10 --skip-verify`) | Week 2 |
| Run both notebooks for the first time (Unsloth/TRL argument names may need fixing) | Weeks 2–3 |
| Report files from the CLAUDE.md output mapping: `.md` matrices, `router_confusion.png`, `accuracy_by_type.png`, `confusion_*.png`, `feature_importance_<vlm>.csv`, `reliance.md` (numbers already exist as CSV) | Weeks 5–7 |
| Demo `--listen N` (microphone); today the demo takes `--question` or `--wav` | Week 6 |
| Chapter 4 update | Week 7 |

---

## 6. Git state

| Ref | Points to |
|---|---|
| `main` = `origin/main` (GitHub, private) | latest commit on `main` (pushed) |
| tag `v2-structured` | `7464089` restructure merged |
| tag `pre-restructure` | `6fc645e` initial commit |
| branches `restructure`, `claude-md-spec` | merged into `main` (local only) |

On Colab and the demo laptop: `git pull`, then `pip install -r requirements-lock.txt` and
`pip install -e . --no-deps`. `golden_results/` is gitignored, so recreate it on each machine by copying a
known-good `demo_results/`; until then the end-to-end test is skipped.

Code map: `CLAUDE.md` §7. Purpose and research questions: `Project.md`. Setup and commands: `README.md`.
