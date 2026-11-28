"""Quality gate for the live scene frame: fix exposure automatically, else say why it is unusable."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from fydp.data.quality import exposure, fix_exposure, measure, sharpness


@dataclass(frozen=True)
class FrameCheck:
    """Result of the gate: usable frame path, or the reason to retake (blurry | dark | bright)."""

    usable: bool
    path: str
    reason: str | None
    quality: float


def check_frame(path: str, out_dir: Path, blur_ref: float, min_quality: float) -> FrameCheck:
    """Gate one frame; badly exposed frames are gamma-corrected (saved to `out_dir`) before judging."""
    with Image.open(path) as im:
        img = im.convert("RGB")
    m = measure(img, blur_ref)
    original_brightness = m["brightness"]
    if exposure(original_brightness) < 1.0:
        img = fix_exposure(img)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = str(out_dir / f"{Path(path).stem}_adjusted.jpg")
        img.save(path, quality=92)
        m = measure(img, blur_ref)
    if m["quality"] >= min_quality:
        return FrameCheck(True, path, None, m["quality"])
    if sharpness(m["blur"], blur_ref) <= exposure(m["brightness"]):
        reason = "blurry"
    else:
        reason = "dark" if original_brightness < 0.5 else "bright"
    return FrameCheck(False, path, reason, m["quality"])
