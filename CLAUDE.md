# CLAUDE.md — FYDP v2 project brief

## 1. What this is
Final-year design project: calibrated, non-visual confidence communication for egocentric episodic memory
recall, built for blind and low-vision users. A wearable camera keeps a photo memory. The user asks where
something is, and the system answers out loud only as confidently as the evidence allows: ANSWER /
QUALIFY / VERIFY / ABSTAIN.

## 2. Machines
- **Work PC (Windows):** capture (IP Webcam phone app → `capture.ipcam_url`), Ollama, `configs/pc.yaml`.
- **Colab (GPU):** big runs and fine-tuning, `configs/colab.yaml`, `notebooks/`.
- **Demo laptop:** live demo, `configs/demo_laptop.yaml`.
- **Anywhere:** `configs/synthetic.yaml` runs the whole pipeline on synthetic data with mock models.

## 3. Phases
1. **p1** capture → ground truth from scripts → memory.db (quality, dedup, captions, evidence repair) → retrieval tuning
2. **p2** every answerer model runs on every question: initial answer, re-asks, per-photo calls, verify stage
3. **p3** 10 reliability features → 5 classifiers, nested GroupKFold by session, Platt calibration
4. **p4** threshold search on utility, out-of-fold decisions, bootstrap CIs, feature-group ablations, figures

## 4. Rules
- Behaviour changes need a reason. After any refactor, `pytest -q` must pass: `test_synthetic_e2e.py`
  compares a fresh synthetic run to `golden_results/` (gitignored; recreate it by copying `demo_results/`
  from a known-good commit).
- Features never read ground truth (`tests/test_no_leakage.py`). Ground truth is joined only in `evaluation/runner.py`.
- All prompt text lives in `models/prompts.py`, and fine-tuning data uses the same functions.
- All settings live in `configs/base.yaml`. Device files hold only paths and device values. Code reads
  settings through `load_config()` and paths through `paths.Paths`.
- All SQLite access goes through `db/store.py` (journal_mode=DELETE).
- Imports go one way (`tests/test_layers.py`): scripts → pipeline/decision/evaluation → reliability →
  memory/models → db/data → config.
- Scripts are thin: parse args, load config, call one function, print a summary.
- Seeds stay fixed (`seed: 42`). Mock models seed every reply from a stable hash of its inputs.

## 5. Commands
```bash
pip install -e .
python scripts/run_synthetic.py && pytest -q
python scripts/p1_build_db.py --config configs/pc.yaml
python scripts/p2_run_models.py --config configs/pc.yaml
python scripts/p3_reliability.py --config configs/pc.yaml
python scripts/p4_evaluate.py --config configs/pc.yaml
python scripts/demo.py --config configs/demo_laptop.yaml --text "Where are my keys?"
```

## 6. Data layout
`data/sessions/<sid>/{photos/, photos.csv, script.csv, questions.csv, session.json}`, `data/ground_truth.csv`,
`results/p1..p4/`, `models/`. Times are seconds since the session started.

## 7. Code map (`src/fydp/`)
| module | job |
|---|---|
| `config.py` | `load_config`: `extends`, deep merge, paths resolved from each file's folder |
| `paths.py` | `Paths`: every file location |
| `db/schema.py`, `db/store.py` | tables; `connect()` and all reads/writes; `Photo` record |
| `data/capture.py` | IP-camera snapshot loop |
| `data/quality.py` | blur, exposure, pHash, degradations, exposure fix |
| `data/augment.py` | seeded degraded copies (`p1_build_db.py --augment`) |
| `data/ground_truth.py` | latest event before ask, evidence window, tags; `Question`; `load_questions` (no answers) |
| `data/vizwiz.py` | VizWiz → SFT jsonl using `models/prompts.py` |
| `data/synthetic.py` | synthetic sessions for the mock pipeline |
| `memory/ingest.py` | `build_db`: quality gate, dedup, captions, evidence repair |
| `memory/captioning.py` | captions through a cache in memory.db |
| `memory/retrieval.py` | TF-IDF / BM25 + keyword boost + recency, Recall@K, MRR, `tune` |
| `models/base.py` | `VLMClient`, `VLMAnswer`, `parse_json`, `normalize_text`, `is_unknown` |
| `models/prompts.py` | the only prompt text (leaf module) |
| `models/openai_compat.py` | Ollama / vLLM client |
| `models/mock.py` | mock VLMs that see through `synthetic_truth.csv` |
| `models/registry.py` | clients from `cfg["models"]` |
| `pipeline/router.py` | scene / memory / off-topic; yes-no vs where |
| `pipeline/frame_adjust.py` | live frame gate with exposure fix |
| `pipeline/answering.py` | `run_models`: initial, re-asks, per-photo, verify |
| `pipeline/live.py` | one live demo turn |
| `reliability/features.py` | the 10 features + groups |
| `reliability/classifiers.py` | logreg, rf, gb, svm, knn + grids |
| `reliability/calibration.py` | Platt scaling |
| `reliability/cv.py` | `nested_oof`, `fit_calibrated` |
| `decision/controller.py` | `Thresholds`, `Decision`, `decide`, `utility`, `search_thresholds` |
| `decision/responses.py` | spoken wording, last seen N minutes ago, off-topic and retake replies |
| `evaluation/matching.py` | `is_correct` + `_SYNONYMS` |
| `evaluation/metrics.py` | ECE, Brier, AUROC, AURC, confusion, risk-coverage, bootstrap |
| `evaluation/ablations.py` | feature-group ablations |
| `evaluation/plots.py` | figures |
| `evaluation/runner.py` | `run_reliability` (p3), `run_evaluation` (p4), `answers_table` |
| `speech/stt.py`, `speech/tts.py` | faster-whisper / pyttsx3 (optional) |
