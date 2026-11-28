"""Every file location the project uses, derived from cfg['paths'] (no path strings elsewhere).

Data root layout (CLAUDE.md section 6): photos/<session>/, scene/<group>/, scripts_sessions/, vizwiz/.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    """data/ (inputs), results/p1..p4 (outputs) and models/ (weights) for one config."""

    data: Path
    results: Path
    models: Path

    @classmethod
    def from_config(cls, cfg: dict) -> "Paths":
        """Build from the resolved `paths:` section of a loaded config."""
        p = cfg["paths"]
        return cls(Path(p["data"]), Path(p["results"]), Path(p["models"]))

    # ---- memory sessions: photos/<sid>/{*.jpg, photos.csv, session.json}
    def sessions(self) -> list[str]:
        """Memory session ids that have a photos.csv, sorted."""
        root = self.data / "photos"
        return sorted(d.name for d in root.iterdir() if (d / "photos.csv").exists()) if root.exists() else []

    def photos_dir(self, sid: str) -> Path:
        """Captured frames of a session."""
        return self.data / "photos" / sid

    def photos_csv(self, sid: str) -> Path:
        """photo_id, t (seconds since capture start), file."""
        return self.photos_dir(sid) / "photos.csv"

    def session_json(self, sid: str) -> Path:
        """start_ts (epoch) of a live capture session."""
        return self.photos_dir(sid) / "session.json"

    # ---- scripts: scripts_sessions/<sid>_script.csv, <sid>_questions.csv, scene_questions.csv
    @property
    def scripts(self) -> Path:
        """Folder with session scripts and question files."""
        return self.data / "scripts_sessions"

    def script_sessions(self) -> list[str]:
        """Session ids that have a script, sorted."""
        return sorted(p.name.removesuffix("_script.csv") for p in self.scripts.glob("*_script.csv"))

    def script_csv(self, sid: str) -> Path:
        """t_min, event, object, value, note (first line: '# <clock start>')."""
        return self.scripts / f"{sid}_script.csv"

    def questions_csv(self, sid: str) -> Path:
        """q_id, ask_t_min, type, question."""
        return self.scripts / f"{sid}_questions.csv"

    @property
    def scene_questions(self) -> Path:
        """q_id, group, photo, question, answer."""
        return self.scripts / "scene_questions.csv"

    # ---- scene photos: scene/<group>/<id>.jpg and <id>_retake.jpg
    @property
    def scene(self) -> Path:
        """Scene photo groups."""
        return self.data / "scene"

    def scene_file(self, ref: str) -> Path:
        """File of a scene photo reference: '<group>/<file>' or '<group>/<file>#<kind>' (augmented copy)."""
        if "#" in ref:
            rel, kind = ref.split("#", 1)
            return self.augmented / Path(rel).parent / f"{Path(rel).stem}_{kind}.jpg"
        return self.scene / ref

    @property
    def ground_truth(self) -> Path:
        """Built by make_gt_from_script.py."""
        return self.data / "ground_truth.csv"

    @property
    def synthetic_truth(self) -> Path:
        """What each synthetic photo shows (read only by the mock models)."""
        return self.data / "synthetic_truth.csv"

    # ---- VizWiz
    def vizwiz_annotations(self, split: str) -> Path:
        """VizWiz download layout: data/vizwiz/Annotations/<split>.json."""
        return self.data / "vizwiz" / "Annotations" / f"{split}.json"

    def vizwiz_images(self, split: str) -> Path:
        """VizWiz images: data/vizwiz/<split>/."""
        return self.data / "vizwiz" / split

    def vizwiz_sft(self, split: str) -> Path:
        """SFT jsonl for fine-tuning."""
        return self.data / f"vizwiz_sft_{split}.jsonl"

    # ---- outputs
    def phase(self, n: int) -> Path:
        """results/p<n>."""
        return self.results / f"p{n}"

    @property
    def db(self) -> Path:
        """The memory database."""
        return self.phase(1) / "memory.db"

    @property
    def augmented(self) -> Path:
        """Degraded scene-photo copies made by --augment."""
        return self.phase(1) / "augmented"

    @property
    def frames(self) -> Path:
        """Exposure-adjusted scene frames (phase 2 and live)."""
        return self.phase(2) / "frames"

    @property
    def retrieval_tuning(self) -> Path:
        """Grid search table of retrieval settings."""
        return self.phase(1) / "retrieval_tuning.csv"

    @property
    def retrieval_heldout(self) -> Path:
        """Recall@K / MRR of the chosen setting on the tune and held-out sessions."""
        return self.phase(1) / "retrieval_heldout.csv"

    @property
    def best_retrieval(self) -> Path:
        """Chosen retrieval settings (used by phase 2 and the demo)."""
        return self.phase(1) / "best_retrieval.json"

    def answers(self, model: str) -> Path:
        """Phase 2 answer records of one answerer model."""
        return self.phase(2) / model / "answers.jsonl"

    def p3(self, model: str | None = None) -> Path:
        """Phase 3 folder (per model when given)."""
        return self.phase(3) / model if model else self.phase(3)

    def final_model(self, model: str) -> Path:
        """Calibrated reliability model of one VLM."""
        return self.phase(3) / f"final_{model}.joblib"

    def p4(self, model: str | None = None) -> Path:
        """Phase 4 folder (per model when given)."""
        return self.phase(4) / model if model else self.phase(4)

    @property
    def live(self) -> Path:
        """Snapshots taken by the live demo."""
        return self.results / "live"
