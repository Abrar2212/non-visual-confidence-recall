import numpy as np
from PIL import Image, ImageFilter

from fydp.data.quality import exposure, hamming, image_quality, measure, percentile, phash
from fydp.db.store import Photo
from fydp.memory.ingest import find_duplicates, repair_evidence
from fydp.pipeline.frame_adjust import prepare_frame

QC = {"blur_ref": 150.0, "clip_low": 5, "clip_high": 250}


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


def test_blur_darkness_and_clipping_lower_quality():
    sharp = measure(_scene(), QC)
    assert measure(_scene().filter(ImageFilter.GaussianBlur(4)), QC)["quality"] < sharp["quality"]
    assert measure(_scene(scale=0.15), QC)["quality"] < sharp["quality"]
    assert measure(_scene(scale=3.0), QC)["clipping"] > sharp["clipping"]


def test_image_quality_feature_is_percentile_times_exposure_times_unclipped():
    assert percentile(5, [1, 2, 5, 9]) == 0.75 and percentile(0, []) == 0.5
    assert image_quality(0.8, 0.5, 0.1) == 0.8 * exposure(0.5) * 0.9


def test_dedup_maps_consecutive_repeats_to_the_kept_photo():
    p = [Photo(f"p{i}", "s", float(i), "", phash=h) for i, h in enumerate(["0" * 16, "0" * 15 + "1", "f" * 16])]
    assert find_duplicates(p, max_hamming=4) == {"p1": "p0"}


def test_evidence_repair_follows_duplicates_and_drops_unusable():
    assert repair_evidence({"q": ["p1", "p0", "p2", "p3"]}, {"p1": "p0"}, {"p2"}) == {"q": ["p0", "p3"]}


def test_frame_adjustment_fixes_dark_frames(tmp_path):
    dark = tmp_path / "dark.jpg"
    _scene(scale=0.2).save(dark, quality=95)
    photo = prepare_frame(dark, "scene:g1/dark.jpg", "g1", 0.0, tmp_path / "frames", QC, [10.0, 100.0, 1000.0])
    assert photo.path.endswith("_adjusted.jpg") and 0.35 <= photo.brightness <= 0.65
    clear = tmp_path / "clear.jpg"
    _scene().save(clear, quality=95)
    assert prepare_frame(clear, "c", "g1", 0.0, tmp_path / "frames", QC, []).path == str(clear)
