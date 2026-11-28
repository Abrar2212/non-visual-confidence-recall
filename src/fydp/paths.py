"""Every file location the project uses, derived from cfg['paths'] (no path strings elsewhere)."""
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

    # ---- Phase 1 inputs: data/sessions/<sid>/{photos/, photos.csv, script.csv, questions.csv}
    def sessions(self) -> list[str]:
        """Session ids (sub-folders of data/sessions), sorted."""
        root = self.data / "sessions"
        return sorted(d.name for d in root.iterdir() if d.is_dir()) if root.exists() else []

    def session(self, sid: str) -> Path:
        """Folder of one recording session."""
        return self.data / "sessions" / sid

    def photos_dir(self, sid: str) -> Path:
        """Captured frames of a session."""
        return self.session(sid) / "photos"

    def photos_csv(self, sid: str) -> Path:
        """photo_id, t (seconds since session start), file."""
        return self.session(sid) / "photos.csv"

    def session_json(self, sid: str) -> Path:
        """start_ts of a live capture session."""
        return self.session(sid) / "session.json"

    def script_csv(self, sid: str) -> Path:
        """Scripted events: t, object, location."""
        return self.session(sid) / "script.csv"

    def questions_csv(self, sid: str) -> Path:
        """Questions asked: t, question, object, qtype, location."""
        return self.session(sid) / "questions.csv"

    @property
    def ground_truth(self) -> Path:
        """Built by make_gt_from_script.py."""
        return self.data / "ground_truth.csv"

    @property
    def synthetic_truth(self) -> Path:
        """What each synthetic photo shows (read only by the mock models)."""
        return self.data / "synthetic_truth.csv"

    def vizwiz_annotations(self, split: str) -> Path:
        """VizWiz download layout: data/vizwiz/Annotations/<split>.json."""
        return self.data / "vizwiz" / "Annotations" / f"{split}.json"

    def vizwiz_images(self, split: str) -> Path:
        """VizWiz images: data/vizwiz/<split>/."""
        return self.data / "vizwiz" / split

    def vizwiz_sft(self, split: str) -> Path:
        """SFT jsonl for fine-tuning."""
        return self.data / f"vizwiz_sft_{split}.jsonl"

    # ---- Outputs
    def phase(self, n: int) -> Path:
        """results/p<n>."""
        return self.results / f"p{n}"

    @property
    def db(self) -> Path:
        """The memory database."""
        return self.phase(1) / "memory.db"

    @property
    def augmented(self) -> Path:
        """Degraded photo copies made by --augment."""
        return self.phase(1) / "augmented"

    @property
    def retrieval_tuning(self) -> Path:
        """Grid search table of retrieval settings."""
        return self.phase(1) / "retrieval_tuning.csv"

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

    def p4(self, model: str | None = None) -> Path:
        """Phase 4 folder (per model when given)."""
        return self.phase(4) / model if model else self.phase(4)

    @property
    def live(self) -> Path:
        """Adjusted frames written by the live demo."""
        return self.results / "live"
