# non-visual-confidence-recall (FYDP v2)

Calibrated, non-visual confidence for egocentric episodic memory recall, built for blind and low-vision users.
A wearable or phone camera takes photos as the user moves around. Later the user asks
*"Where did I leave my keys?"*. The system finds the relevant photos, asks a vision-language model, and
estimates how likely the answer is to be right. Then it decides whether to **answer**, answer with a
hedge (**qualify**), **verify** with more photos, or **abstain**, and says the result out loud.

## Setup

**Windows (work PC / demo laptop)**, Python 3.10+:

```bash
git clone https://github.com/Abrar2212/non-visual-confidence-recall.git
cd non-visual-confidence-recall
pip install -e .
pip install -r requirements.txt            # adds pytest
pip install -r requirements-models.txt     # optional: speech for the live demo
```

VLMs run in [Ollama](https://ollama.com) and are called through its OpenAI-compatible API:
`ollama pull qwen3-vl:8b`.

**Colab:** open `notebooks/colab_runs.ipynb`. It mounts Drive, pulls the repo, starts Ollama, copies
`memory.db` to local disk, runs everything and copies the results back.

## Check that it works (no GPU, no network)

```bash
python scripts/run_synthetic.py      # synthetic data + mock models, ~20 s -> demo_data/, demo_results/
pytest -q
```

## Real pipeline

Every script takes `--config` (default `configs/pc.yaml`; use `configs/colab.yaml` or
`configs/demo_laptop.yaml` on those machines).

| step | command | output |
|---|---|---|
| capture | `python scripts/p1_capture.py --session s01` | `data/sessions/s01/photos/`, `photos.csv` |
| ground truth | write `script.csv` + `questions.csv` per session, then `python scripts/make_gt_from_script.py` | `data/ground_truth.csv` |
| memory db | `python scripts/p1_build_db.py [--augment]` | `results/p1/memory.db` |
| retrieval | `python scripts/p1_tune_retrieval.py` | `results/p1/retrieval_tuning.csv`, `best_retrieval.json` |
| answers | `python scripts/p2_run_models.py` (inspect: `scripts/show_answers.py`) | `results/p2/<model>/answers.jsonl` |
| reliability | `python scripts/p3_reliability.py` | `results/p3/metrics_matrix.csv`, `<model>/oof.csv`, `final_model.joblib` |
| evaluation | `python scripts/p4_evaluate.py` | `results/p4/summary.csv`, `<model>/thresholds.json`, `decision_matrix.csv`, `ablations.csv`, `figures/` |
| demo | `python scripts/demo.py --text "Where are my keys?"` (or `--wav q.wav`) | spoken reply |
| fine-tune data | `python scripts/make_vizwiz_sft.py` | `data/vizwiz_sft_train.jsonl` (then `notebooks/finetune_qwen3vl.ipynb`) |

Session file formats (times are seconds since the session started):

- `script.csv`: `t,object,location` records each time something was put down.
- `questions.csv`: `t,question,object,qtype,location`, where `qtype` is `where` or `yesno`, and `location` is the place asked about in a yes/no question.

`data/`, `results/`, `models/`, `demo_data/`, `demo_results/` and `golden_results/` are gitignored.
Settings are in `configs/base.yaml`; the device files only set paths (and the camera URL).
