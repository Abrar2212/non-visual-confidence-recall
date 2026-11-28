# CLAUDE.md — FYDP v2 project brief and workflow

Read this file first. It explains the project, the full workflow, the code layout and the rules
for working in this repo. Put it in the repo root (`fydp_v2/CLAUDE.md`). Claude Code loads it
automatically. For other agents (e.g. Antigravity), copy it as `AGENTS.md` too.

Last updated: 2026-11-28. Defence: about late January 2027 (8-week plan, see section 8).

---

## 1. What this project is

**Title:** Calibrated Non-Visual Confidence Communication for Egocentric Episodic Memory Recall in Blind Users.

**One line:** a blind user asks a spoken question ("Where did I leave my keys?" / "What is in front of me?").
The system answers from photos and decides whether to **ANSWER**, **QUALIFY**, **VERIFY** or **ABSTAIN**,
based on a calibrated probability that its answer is correct.

**The research contribution is the reliability engine**, not episodic memory:
- Episodic memory (photo log + retrieval) is existing work. It is only the **testbed**.
- New parts: memory-aware reliability features (freshness, conflict, retrieval margin), a calibrated
  P(correct) with four actions instead of yes/no abstain, verification by collecting new evidence,
  spoken uncertainty for blind users (no raw probabilities), and base vs fine-tuned comparison
  (fine-tuning may raise overconfidence).
- Closest prior work to position against: Whitehead et al., ECCV 2022, "Reliable Visual Question
  Answering: Abstain Rather Than Answer Incorrectly"; VizWiz answerability prediction.

**Headline result we aim for:** "The full system cut confident errors from X% to Y% while still
answering Z% of questions, and memory features matter beyond plain photo VQA (ablation)."

**Not a general chatbot.** It answers only:
- current scene: what is this, colour, on/off, what does the label say
- memory: object location, object state, whether a person was there

Excluded: general knowledge, chat, action/event-order questions (photos are 5 s apart).
Off-topic questions get a fixed reply: "I can only answer about things around you or things you've seen."

---

## 2. Hard constraints

- **No cloud APIs.** Local models only, served by **Ollama** (OpenAI-compatible endpoint
  `http://localhost:11434/v1`). Gemini and SmolVLM are dropped; remove them wherever they appear.
- **One model must be fine-tuned** (LoRA with Unsloth on Colab).
- **Photos, not video** (faculty decision): one photo every 5 s from a phone camera.
- Must deliver: a tuned database/retrieval, matrices (tables/confusion matrices), multiple models.

---

## 3. Pipeline

```
voice question
  -> STT (faster-whisper)
  -> rule-based router: current-scene | memory | off-topic
      current-scene: on-demand photo -> quality gate -> frame adjustment
      memory:        top-K retrieval from memory.db (K = 2), BM25/TF-IDF + keyword boost + recency
  -> VLM answers as JSON {answer, visible, directness, confidence}
  -> 10 reliability features
  -> reliability classifier + Platt scaling -> calibrated p = P(correct)
  -> decision controller
        p >= tau_A            -> ANSWER
        tau_Q <= p < tau_A    -> QUALIFY
        p < tau_Q (1st time)  -> VERIFY (retake photo / 2K + newer memory photos), same VLM once
        p < tau_Q after VERIFY-> ABSTAIN
  -> response formatter (memory answers include "last seen N minutes ago")
  -> TTS (pyttsx3)
```

Threshold rule: lowest tau_A with ANSWER precision >= 0.90; lowest tau_Q with QUALIFY precision >= 0.60
(grid step and targets in `configs/base.yaml` under `controller`).

### The 10 reliability features

| Feature | Meaning | Source |
|---|---|---|
| image_quality | sharpness percentile, exposure, clipping of evidence photo | quality metrics |
| visibility | clear 1, partial 0.5, not visible 0 | VLM JSON |
| directness | read from photo 1, guessed 0 | VLM JSON |
| retrieval_score | top-1 search score | retrieval |
| retrieval_margin | top-1 minus top-2 | retrieval |
| freshness | log(1 + minutes since evidence photo) — the "last seen" age | timestamps |
| conflict | single-photo answers disagree | per-photo calls |
| consistency | share of re-asks agreeing | re-ask calls |
| model_agreement | share of other VLMs giving the same answer | multiple models |
| is_memory | memory 1 / scene 0 | router |

### Exact definitions (source of truth; if `fydp/features.py`, `fydp/vlm.py` or `fydp/decision.py` from `fydp_v2.zip` already implement these, keep that code and check it matches)

**VLM JSON fields** (every model call returns these):
- `answer`: short text; `"not visible"` when the model cannot see it. "not visible" is never marked correct.
- `visible`: `clear` -> 1, `partial` -> 0.5, `not visible` -> 0.
- `directness`: 1 = the answer is read straight off the photo (object/text clearly in view);
  0 = inferred or guessed (e.g. "probably in the bag" because a bag is visible but the keys are not).
  For memory questions, the model also names `evidence_photo` (which retrieved photo it used).
- `confidence`: the model's own 0–1 confidence. Used only as the self-confidence **baseline** and
  never as one of the 10 features.

**Calls per question, initial stage:**
- Memory: 1 joint answer on the top-K photos (K = 2) + 2 re-phrased re-asks + 1 answer per photo
  for each of the top-2 photos (`answering.perphoto_cap = 2`) = 5 calls.
- Scene: 1 answer + 2 re-asks on the single photo = 3 calls.

**Features from those calls:**
- `consistency` = share of the 2 re-asks whose answer matches the joint answer (0, 0.5, 1).
- `conflict` (memory only) = 1 if the per-photo answers disagree with each other or with the joint
  answer, else 0. Scene questions: 0 (single photo, nothing to conflict with).
- `freshness` = log(1 + minutes from the evidence photo's timestamp to query_time).
  Scene: 0 (photo taken at question time).
- `model_agreement` = share of the other VLMs whose joint answer matches this one.
- Matching (for consistency, conflict, agreement and correctness) uses the same rule as grading:
  yes/no match, all gold words present (with `_SYNONYMS`), or fuzzy similarity >= 0.85.

### VERIFY flow (exact)

VERIFY = **collect new evidence, then re-run the same VLM once.** It is not asking a different model.

1. Initial stage gives p. If p >= tau_A -> ANSWER; tau_Q <= p < tau_A -> QUALIFY; p < tau_Q -> VERIFY.
2. **New evidence:**
   - **Scene question:** a new photo. Live: speak "Hold the phone steady and move a bit closer",
     take a fresh photo (`--ipcam`). Offline: use the recorded `<id>_retake.jpg`
     (`retake_photo` column). For augmented copies (blurred/dark/half-framed), the retake is the
     clear original photo.
   - **Memory question:** **not** a fresh photo of the room (the question is about the past; the
     object may not be in view now). New evidence = a wider memory search: the top-2K photos
     (K = 2 -> 4) **plus newer photos**, meaning matching photos taken after the current evidence
     photo and before query_time (catches a later move).
3. Re-run the same VLM with the same call pattern (memory: 5 calls on the new photo set; scene:
   3 calls on the retake). Recompute all features from the new evidence and recompute p.
4. Second decision: p >= tau_A -> ANSWER; tau_Q <= p < tau_A -> QUALIFY; otherwise -> **ABSTAIN**.
   **Only one VERIFY per question**; never loop.
5. Offline evaluation: `p2_run_models.py` stores both stages (do not use `--skip-verify` for the
   real run); `p4_evaluate.py` replays the rule using the stored answers and reports verify
   rate and how many wrong first answers verification fixed.

**Why "last seen" matters:** the correct memory answer is the newest matching photo before the
question time. Older sightings are stale (object moved). It defines ground truth, the retrieval
hit rule, the freshness and conflict features, and the spoken reason.

### Reliability classifiers (per VLM)

Logistic regression, random forest, gradient boosting, SVM (RBF), MLP. Baselines: VLM
self-confidence, top-1 retrieval score. Nested GroupKFold by session (outer 5, inner 3),
GridSearchCV on Brier, Platt scaling fitted on inner held-out scores only. Best = lowest Brier
(ties: lowest ECE). Saved as `final_<vlm>.joblib`.

---

## 4. Models

| Name in config | Ollama tag (verify with `ollama list`) | Role |
|---|---|---|
| qwen3vl_4b | `qwen3-vl:4b-instruct` | base model and photo captioner |
| qwen3vl_ft | `qwen3vl-ft` (imported GGUF) | LoRA fine-tuned Qwen3-VL (4B, or 2B if too slow) |
| gemma3_4b | `gemma3:4b` | different family, for a fair comparison |

All are `type: openai_compat`. Fine-tune fallback: serve the merged model with vLLM on Colab
(`vllm serve <merged> --port 8000`, `base_url: http://localhost:8000/v1`).

---

## 5. Data

### Final scope

- **5 memory sessions** S01–S05, 12–15 min each, scripted, in 3 places. All used for evaluation
  and reliability models (5 sessions + 6 scene groups = 11 groups for 5-fold grouped CV).
- **6 scene groups** scene_g1–g6, 10 photos each (6 degraded, 4 clear), each with `<id>_retake.jpg`.
- **About 120 questions:** 60 memory (30 location, 15 state, 15 person) + 60 scene.
- **VizWiz** (public, blind photographers): train subset for fine-tuning only (2,000 answerable +
  500 unanswerable); 200 val items for a quick check. Never mixed with own sessions.
- **Split by session, never by question.**
- Dropped: Ego4D, LSC, dense/hybrid retrieval.

### Scripted ground truth (no hand annotation)

Each session has a script and a question file in `FYDP_data/scripts_sessions/`:

```csv
# S01_script.csv  (first line comment holds the real clock start time)
t_min,event,object,value,note
0,place,keys,desk,start
4,move,keys,kitchen shelf,moved 1st time
6,person_enter,Rafi,,consent given
8,state,bottle,open,
11,move,keys,bag,moved 2nd time
13,end,,,
```

```csv
# S01_questions.csv
q_id,ask_t_min,type,question
S01_Q01,13,location,Where did I leave my keys?
S01_Q02,7,location,Where are my keys?
```

Rules: answer = latest event for that object before the ask time; evidence photos = photos from
that event to +20 s (the wearer looks at the object 10–15 s after each event). Every session has:
object moved twice, look-alike pair, dark corner, person enter/leave, long gap (10+ min), state change.

### `ground_truth.csv` columns (expected by `p1_build_db.py`)

question_id, session_id, question, type (location|state|person|scene), query_time,
answer, evidence_photo_ids (`;`-separated), difficulty_tags (`;`-separated:
moved_twice, long_gap, lookalike, dark, person), scene_photo, retake_photo.

### Storage: SQLite `memory.db`

Tables include photos (id, session, timestamp, path, phash, sharpness, brightness, kept),
captions, questions, model answers, features, decisions. Photos stay as files; DB stores paths.

---

## 6. Devices, folders and rules

| Device | Job |
|---|---|
| Work PC (Windows) | recording, code, Phases 3–4, report |
| Colab Pro (L4 GPU, High-RAM) | captioning, fine-tuning, all long model runs |
| Demo laptop | live demo only |

- Code: private GitHub repo `fydp_v2`. `git pull` before work, `git push` after.
- Data: Google Drive `FYDP_data/` = `photos/ scene/ vizwiz/ scripts_sessions/ results/ models/`.
- Configs: `configs/pc.yaml`, `configs/colab.yaml` (`/content/drive/MyDrive/FYDP_data`),
  `configs/demo_laptop.yaml`, all extending `configs/base.yaml`. Paths come from config, never hardcoded.

**Rules (do not break):**
1. Never commit `data/`, `results/`, `models/`, `demo_data/`, `demo_results/`, `.venv/`, `*.db`, `*.gguf`.
2. **One writer for `memory.db` at a time.** Copy to local disk, write, copy back to Drive.
   Never open SQLite directly on a synced/mounted Drive path. Use journal mode DELETE, not WAL.
3. `results/` is the only source of numbers for the report. Never type numbers from memory.
4. Anything marked SYNTHETIC DEMO DATA never goes in the report.
5. Training prompt text must be identical to the inference prompt: both come from `src/fydp/models/prompts.py`.
6. Disconnect the Colab runtime when idle.

---

## 7. Code map

Installable package `src/fydp/` (`pip install -e .`). Imports go one way (`tests/test_layers.py`):
scripts -> pipeline/decision/evaluation -> reliability -> memory/models -> db/data -> config.

| File | Purpose |
|---|---|
| configs/base.yaml | every setting (models, retrieval, answering, reliability, controller, ...) |
| configs/pc.yaml, colab.yaml, demo_laptop.yaml | `extends: base.yaml`; only paths (+ `capture.ipcam_url` on pc) |
| configs/synthetic.yaml | SYNTHETIC DEMO DATA: demo_data/, demo_results/, mock models |
| src/fydp/config.py | `load_config`: `extends`, deep merge, relative paths resolved from the config's folder |
| src/fydp/paths.py | `Paths`: every file location (Drive layout photos/ scene/ scripts_sessions/ vizwiz/) |
| src/fydp/db/schema.py, db/store.py | SQLite tables; the only db access (`connect`, journal_mode=DELETE); `Photo`, `Question` |
| src/fydp/data/capture.py | IP Webcam snapshot and the 5-second capture loop |
| src/fydp/data/quality.py | blur, exposure, clipping, sharpness percentile, pHash, degradations, exposure fix |
| src/fydp/data/augment.py | blurred/dark/half-framed scene copies (retake = clear original) |
| src/fydp/data/ground_truth.py | scripts + questions -> ground_truth.csv (section 5 rules, difficulty tags, scene merge) |
| src/fydp/data/vizwiz.py | VizWiz -> SFT jsonl with the inference prompt |
| src/fydp/data/synthetic.py | SYNTHETIC DEMO DATA in the real formats |
| src/fydp/memory/ingest.py | dedup, quality gate, evidence repair, captions, questions table -> memory.db |
| src/fydp/memory/captioning.py | captions through a cache in memory.db |
| src/fydp/memory/retrieval.py | TF-IDF, BM25 + keyword boost + recency; Recall@K, MRR; tuning grid |
| src/fydp/models/prompts.py | THE prompt text (inference and fine-tuning) |
| src/fydp/models/base.py | `VLMClient`, `VLMAnswer` (answer, visible, directness, confidence, evidence_photo), JSON parsing |
| src/fydp/models/openai_compat.py | Ollama / vLLM client (no cloud clients) |
| src/fydp/models/mock.py, models/registry.py | mock VLMs for synthetic runs; clients from `models:` |
| src/fydp/pipeline/router.py | scene / memory / off-topic |
| src/fydp/pipeline/frame_adjust.py | scene quality gate + exposure fix |
| src/fydp/pipeline/answering.py | call pattern per stage, VERIFY evidence (2K + newer / retake), p2 runner (resumable) |
| src/fydp/pipeline/live.py | one live demo turn |
| src/fydp/reliability/features.py | the 10 reliability features |
| src/fydp/reliability/classifiers.py, calibration.py, cv.py | 5 classifiers, Platt scaling, nested GroupKFold |
| src/fydp/decision/controller.py | ANSWER/QUALIFY/VERIFY/ABSTAIN rule, precision-target thresholds |
| src/fydp/decision/responses.py | spoken responses ("last seen N minutes ago", reasons, off-topic) |
| src/fydp/evaluation/matching.py | answer matching (`_SYNONYMS`, fuzzy), shared by grading and features |
| src/fydp/evaluation/metrics.py, plots.py, ablations.py | ECE, Brier, AUROC, AURC, confusion, risk-coverage, bootstrap; figures; ablations |
| src/fydp/evaluation/runner.py | phase 3 (`run_reliability`) and phase 4 (`run_evaluation`) |
| src/fydp/speech/stt.py, speech/tts.py | faster-whisper, pyttsx3 |
| scripts/p1_capture.py | photo every 5 s from IP Webcam (`capture.ipcam_url`) |
| scripts/make_gt_from_script.py | scripts + question CSVs + photo times -> `ground_truth.csv` |
| scripts/p1_build_db.py | dedup, quality, evidence repair, augmentation, captioning |
| scripts/p1_tune_retrieval.py | retrieval grid, `best_retrieval.json` |
| scripts/p2_run_models.py | all VLMs, initial + verify stages; resumable (`--limit`, `--skip-verify`, `--fresh`) |
| scripts/show_answers.py | answers vs ground truth |
| scripts/p3_reliability.py | features, classifiers, calibration, matrices |
| scripts/p4_evaluate.py | thresholds, decision matrix, reliance, ablations |
| scripts/demo.py | live demo (`--qid`, `--question --session`, `--ipcam`, `--wav`, `--vlm`, `--no-agreement`) |
| scripts/make_vizwiz_sft.py | VizWiz train/val -> SFT jsonl |
| scripts/make_synthetic.py, run_synthetic.py | synthetic data; full synthetic run (replaces run_demo.sh) |
| tests/ | `pytest -q`; `test_synthetic_e2e.py` compares a fresh run to `golden_results/` |

### Code still to write (task queue)

- [x] `.gitignore`, three device configs, models block -> 3 Ollama models, captioner -> qwen3vl_4b,
      retrieval grid -> TF-IDF/BM25 only.
- [x] `scripts/make_gt_from_script.py` — scripts + question CSVs + photo timestamps -> `data/ground_truth.csv`
      (rules in section 5), auto difficulty tags, merges `scene_questions.csv`. (Tested on synthetic data only.)
- [x] `scripts/make_vizwiz_sft.py` — VizWiz train -> `vizwiz_sft_train.jsonl`, val -> `vizwiz_sft_val.jsonl`.
      Target JSON: answer = majority of 10 ("not visible" if unanswerable), visible, directness,
      confidence = agreement share rounded to 0.1. (Not yet run on the real VizWiz download.)
- [ ] `notebooks/finetune_qwen3vl.ipynb` — written (Unsloth `FastVisionModel`, `unsloth/Qwen3-VL-4B-Instruct`,
      4-bit, LoRA r=16 alpha=16, language layers only; dry run 50 examples/20 steps; full: 1 epoch,
      batch 2, grad accum 4, lr 2e-4, checkpoint to Drive every 100 steps; merge 16-bit; GGUF q4_K_M
      (+ mmproj); Ollama Modelfile). Not run yet: check current Unsloth docs first (APIs change).
- [ ] `notebooks/colab_runs.ipynb` — written (mount Drive, clone/pull, install + start Ollama, copy
      `memory.db` local, run the scripts, copy back hourly). Not run yet.
- [x] Demo: off-topic guard in the router; "last seen N minutes ago" in memory replies.
- [ ] Demo `--listen N` (record from the microphone); today the demo takes `--question` or `--wav`.
- [ ] Report files from the output mapping (section 8): `.md` matrices, `router_confusion.png`,
      `accuracy_by_type.png`, `confusion_*.png`, `feature_importance_<vlm>.csv`, `reliance.md`
      (the numbers already exist as CSV in results/p1–p4).
- [ ] `requirements-lock.txt` (`pip freeze` on the work PC).
- [ ] Update Chapter 4 (`chapter4_photo_based.tex`): local models, fine-tuning, 10 features,
      5 classifiers, new threshold rule (Eq. 4.1), per-question error rates.

---

## 8. Workflow: 8-week plan

Each week has a "done when" check. If it fails, apply the cut before moving on.

| Week | Dates | Work | Done when | Cut if late |
|---|---|---|---|---|
| 0 | Nov 28–29 | repo, Drive, venv (Python 3.11), Ollama on PC + laptop + Colab, config edits, synthetic run passes | synthetic run OK, both base models answer | — |
| 1 | Nov 29–Dec 5 | objects/places, 5 scripts + question files, IP Webcam set-up, record S01–S05, 60 scene photos + retakes, VizWiz to Drive via Colab wget | all raw data on Drive | 4 sessions, 5 scene groups |
| 2 | Dec 6–12 | `make_gt_from_script.py`, `p1_build_db.py --augment` on Colab, check captions, `p1_tune_retrieval.py`, smoke test `p2_run_models.py --limit 10 --skip-verify` | ~120 questions, Recall@2 >= 0.8, models return JSON | BM25 + recency only |
| 3 | Dec 13–19 | `make_vizwiz_sft.py`, fine-tune on Colab L4, quick check base vs FT on 200 VizWiz val, GGUF -> Ollama | FT model answers JSON | 2B model; vLLM fallback |
| 4 | Dec 20–26 | **CHECKPOINT.** full `p2_run_models.py` (with verify), one model per Colab session, hand-check 10%, router >= 95%, accuracy 60–90%, test features | all models answered + marked, features clean | drop Gemma 3 |
| 5 | Dec 27–Jan 2 | `p3_reliability.py`, sanity checks (AUROC ~1 = leakage), record ECE/Brier/AUROC vs self-confidence, feature importance | `final_<vlm>.joblib` for every model | 3 classifiers |
| 6 | Jan 3–9 | `p4_evaluate.py`, headline numbers, demo polish (off-topic, last seen, voice), demo laptop speed test, pick 5 demo questions | thresholds.json + voice demo works | typed questions |
| 7 | Jan 10–16 | ablations (memory features must matter), final figures, base vs FT table, `git tag v2-final`, Chapter 4 | code tagged, Chapter 4 drafted | use week 8 |
| 8 | Jan 17–23 | buffer, supervisor review, slides (~12), demo laptop checklist, backup video, 2 rehearsals | demo 5/5, report submitted | — |

### Key commands

```bash
# setup (Windows)
py -3.11 -m venv .venv && .venv\Scripts\activate
pip install -e .
pip install -r requirements.txt -r requirements-models.txt
pip freeze > requirements-lock.txt

# synthetic check (before and after every change)
python scripts/run_synthetic.py
pytest -q

# Phase 1 (default --config is configs/pc.yaml)
python scripts/p1_capture.py --session S01 --minutes 14
python scripts/make_gt_from_script.py
python scripts/p1_build_db.py --augment --config configs/colab.yaml
python scripts/p1_tune_retrieval.py

# Phase 2
python scripts/p2_run_models.py --limit 10 --skip-verify      # smoke test
python scripts/p2_run_models.py --config configs/colab.yaml   # full run (resumable; --fresh to restart)
python scripts/show_answers.py --limit 6

# Phase 3-4
python scripts/p3_reliability.py --config configs/pc.yaml
python scripts/p4_evaluate.py --config configs/pc.yaml

# demo (default --config is configs/demo_laptop.yaml)
python scripts/demo.py --qid S03_Q02
python scripts/demo.py --question "Where did I leave my keys?" --session S03
python scripts/demo.py --question "What is this?" --ipcam
python scripts/demo.py --wav question.wav --session S03 --no-agreement
```

### Output -> report mapping

| results/... | Chapter 4 item |
|---|---|
| p1/question_counts.csv, difficulty_tags.csv, sessions_dedup.csv | dataset statistics |
| p1/retrieval_matrix.md, best_retrieval.json | retrieval table |
| p2/model_matrix.md, accuracy_by_type.png, router_confusion.png | baseline (E1) |
| p3/metrics_matrix.md, reliability_<vlm>.png, confusion_*.png, feature_importance_<vlm>.csv | calibration (E3) |
| p4/threshold_tuning.md, thresholds.json | threshold choice |
| p4/decision_matrix.md | decisions + verification (E2, E4) |
| p4/reliance.md | appropriate reliance (E5) |
| p4/ablation_matrix.md | ablation study |
| p4/example_responses.md | example spoken responses |

---

## 9. Instructions for the coding agent

- Before changing code, run the synthetic pipeline (`python scripts/run_synthetic.py`, `pytest -q`) and keep it passing after.
- Small, focused changes. Explain what changed and why in the commit message.
- Read config from YAML; no hardcoded paths, model names or thresholds.
- Never add cloud API calls or keys.
- Never write `memory.db` on a synced Drive path; never commit data or model files.
- Never use ground truth or evidence IDs as reliability features (leakage).
- Keep the train/test split by session; VizWiz only for fine-tuning and the quick check.
- When a step's real-world input is missing (photos, scripts), build and test with synthetic or
  sample data and say what still needs real data.
- Mark any number from synthetic data clearly; never write it into report files.
- Ask before deleting files, rewriting large modules, or changing the research design.
