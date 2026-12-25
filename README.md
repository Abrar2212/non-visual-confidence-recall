# non-visual-confidence-recall (FYDP v2)

Calibrated, non-visual confidence for egocentric episodic memory recall, built for blind and low-vision users.
A phone worn at chest height takes a photo every 5 seconds. The user asks *"Where did I leave my keys?"* or
*"What is in front of me?"*. A local VLM answers, a reliability engine estimates P(answer is correct), and the
system decides to **ANSWER**, **QUALIFY**, **VERIFY** (collect new evidence once) or **ABSTAIN**, then says it
out loud. Project aims: `Project.md`. Build rules and exact definitions: `CLAUDE.md`.

## Setup

**Windows (work PC / demo laptop)**, Python 3.10+:

```bash
git clone https://github.com/Abrar2212/non-visual-confidence-recall.git
cd non-visual-confidence-recall
pip install -e .
pip install -r requirements.txt            # adds pytest
pip install -r requirements-models.txt     # optional: speech for the live demo
ollama pull qwen3.5:4b && ollama pull gemma4:e4b
# Fine-tuned Qwen3.5 4B (qwen35_ft) is served separately via llama.cpp llama-server on :8080/v1
```

Same versions the tests passed with: `pip install -r requirements-lock.txt` then `pip install -e . --no-deps`.

**Colab:** `notebooks/colab_runs.ipynb` (pipeline runs), `notebooks/finetune_qwen3vl.ipynb` (16-bit LoRA → 4-bit GGUF + `mmproj` → `llama-server`).

- **Private repo access:** add a read-only GitHub PAT as `GITHUB_TOKEN` in Colab **Secrets** (key icon on the left) and toggle **Notebook access** ON.
- **Storage layout:** raw VizWiz archives live in `MyDrive/FYDP final documents/Dataset/` (`train.zip`, `val.zip`, `Annotations.zip` for VQA, `annotations.zip` for image-quality labels, `VizWiz_quality_issues_train_val_test.csv`); staged sessions, `vizwiz_sft_*.jsonl`, exported models, and synced results live in `MyDrive/FYDP_data/`. Both notebooks extract/stage active data onto fast local SSD (`/content/data`, `/content/results`) and sync results back to Drive.
- **Sharing the notebook:** `GITHUB_TOKEN` is stored in your personal Colab Secrets and is never shared. Share as **Viewer/Commenter**; teammates who want to run it need Drive folder access plus their own `GITHUB_TOKEN` secret.

> **Note:** VizWiz-Image Quality Issues' `annotations.zip` (296 KB) only contains flaw labels (`flaws`, `unrecognizable`). For `make_vizwiz_sft.py`, keep the official **VizWiz-VQA** `Annotations.zip` (1.71 MB, `question` + `answers`) alongside it.

## Check that it works (no GPU, no network)

```bash
python scripts/run_synthetic.py      # SYNTHETIC DEMO DATA + mock models -> demo_data/, demo_results/
pytest -q                            # ~4 min; the e2e test needs golden_results/ (copy of a known-good demo_results/)
```

## Data (Drive `FYDP_data/`)

```
photos/<S01>/        frames + photos.csv (photo_id,t,file) + session.json   <- p1_capture.py
scene/<scene_g1>/    <id>.jpg and <id>_retake.jpg
scripts_sessions/    S01_script.csv, S01_questions.csv, scene_questions.csv
vizwiz/              Annotations/{train,val}.json, train/, val/
```

- `S01_script.csv`: first line `# 2026-12-01 10:00:00` (clock start), then `t_min,event,object,value,note`.
  Events: `place`, `move`, `state`, `person_enter`, `person_leave`, `end`. Put `lookalike` in the note of a look-alike object.
- `S01_questions.csv`: `q_id,ask_t_min,type,question`, where type is `location`, `state` or `person`.
  Use the same object/person word as the script.
- `scene_questions.csv`: `q_id,group,photo,question,answer`.

## Pipeline

Every script takes `--config` (default `configs/pc.yaml`; use `configs/colab.yaml` or `configs/demo_laptop.yaml`).

| step | command | output |
|---|---|---|
| capture | `python scripts/p1_capture.py --session S01 --minutes 14` | `photos/S01/` |
| ground truth | `python scripts/make_gt_from_script.py` | `ground_truth.csv` |
| memory db | `python scripts/p1_build_db.py --augment` | `results/p1/memory.db`, dataset stats |
| retrieval | `python scripts/p1_tune_retrieval.py` | `results/p1/retrieval_tuning.csv`, `best_retrieval.json` |
| answers | `python scripts/p2_run_models.py --limit 10 --skip-verify` (smoke), then without flags (resumable) | `results/p2/<vlm>/answers.jsonl` |
| inspect | `python scripts/show_answers.py --limit 6` | |
| reliability | `python scripts/p3_reliability.py` | `results/p3/metrics_matrix.csv`, `final_<vlm>.joblib`, `accuracy_by_type.csv` |
| evaluation | `python scripts/p4_evaluate.py` | `results/p4/summary.csv`; per VLM `thresholds.json`, `threshold_tuning.csv`, `decision_matrix.csv`, `ablations.csv`, `example_responses.csv`, `figures/` |
| demo | `python scripts/demo.py --qid S03_Q02` · `--question "Where did I leave my keys?" --session S03` · `--question "What is this?" --ipcam` · `--wav q.wav --no-agreement` | spoken reply |
| fine-tune data | `python scripts/make_vizwiz_sft.py --split train` / `--split val` | `vizwiz_sft_{train,val}.jsonl` |

`data/`, `results/`, `models/`, `demo_data/`, `demo_results/` and `golden_results/` are gitignored.
All settings are in `configs/base.yaml`; the device files only set paths (and the camera URL).
