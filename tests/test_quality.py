import numpy as np
from PIL import Image, ImageFilter

from fydp.data.quality import hamming, measure, phash
from fydp.db.store import Photo
from fydp.memory.ingest import find_duplicates, repair_evidence
from fydp.pipeline.frame_adjust import check_frame


def _scene(seed: int = 0, scale: float = 1.0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.full((96, 128, 3), 120.0)
    arr[20:60, 30:70] = (250, 200, 0)
    arr += rng.normal(0, 8, arr.shape)
    return Image.fromarray(np.clip(arr * scale, 0, 255).astype(np.uint8))


def test_phash_is_stable_for_near_duplicates_and_differs_for_new_content():
    a, b = phash(_scene(0)), phash(_scene(1))
    other = phash(Image.fromarray(np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (96, 1))).convert("RGB"))
    assert hamming(a, b) <= 6 < hamming(a, other)


def test_blur_and_darkness_lower_quality():
    sharp = measure(_scene(), 150)["quality"]
    assert measure(_scene().filter(ImageFilter.GaussianBlur(4)), 150)["quality"] < sharp
    assert measure(_scene(scale=0.15), 150)["quality"] < sharp


def test_dedup_maps_consecutive_repeats_to_the_kept_photo():
    p = [Photo(f"p{i}", "s", float(i), "", phash=h) for i, h in enumerate(["0" * 16, "0" * 15 + "1", "f" * 16])]
    assert find_duplicates(p, max_hamming=4) == {"p1": "p0"}


def test_evidence_repair_follows_duplicates_and_drops_unusable():
    assert repair_evidence({"q": ["p1", "p0", "p2", "p3"]}, {"p1": "p0"}, {"p2"}) == {"q": ["p0", "p3"]}


def test_frame_gate_fixes_dark_frames_and_rejects_blurry_ones(tmp_path):
    dark = tmp_path / "dark.jpg"
    _scene(scale=0.2).save(dark, quality=95)
    fixed = check_frame(str(dark), tmp_path / "live", blur_ref=50, min_quality=0.15)
    assert fixed.usable and fixed.path.endswith("_adjusted.jpg")

    blurry = tmp_path / "blurry.jpg"
    _scene().filter(ImageFilter.GaussianBlur(6)).save(blurry, quality=95)
    rejected = check_frame(str(blurry), tmp_path / "live", blur_ref=150, min_quality=0.15)
    assert (rejected.usable, rejected.reason) == (False, "blurry")
