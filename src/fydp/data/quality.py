"""Image quality: blur (Laplacian variance), exposure, perceptual hash, degradations, exposure fix."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import fft, ndimage


def to_gray(img: Image.Image) -> np.ndarray:
    """Grayscale pixels as float64 in 0..255."""
    return np.asarray(img.convert("L"), dtype=np.float64)


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian: low = blurry."""
    return float(ndimage.laplace(gray).var())


def brightness(gray: np.ndarray) -> float:
    """Mean brightness in 0..1."""
    return float(gray.mean() / 255.0)


def sharpness(blur: float, blur_ref: float) -> float:
    """Blur score scaled to 0..1 (1 = at least as sharp as `blur_ref`)."""
    return float(min(1.0, blur / blur_ref))


def exposure(bright: float) -> float:
    """1 for mean brightness in 0.35..0.65, falling linearly to 0 at black/white."""
    return float(np.clip(1.0 - (abs(bright - 0.5) - 0.15) / 0.35, 0.0, 1.0))


def quality_score(blur: float, bright: float, blur_ref: float) -> float:
    """Overall usability in 0..1 = sharpness x exposure."""
    return sharpness(blur, blur_ref) * exposure(bright)


def phash(img: Image.Image) -> str:
    """64-bit DCT perceptual hash as 16 hex chars."""
    small = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = fft.dctn(small, norm="ortho")[:8, :8].flatten()
    bits = "".join("1" if b else "0" for b in low > np.median(low[1:]))
    return f"{int(bits, 2):016x}"


def hamming(a: str, b: str) -> int:
    """Bit distance between two hex hashes."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def measure(img: Image.Image, blur_ref: float) -> dict[str, float | str]:
    """blur, brightness, quality and phash of one image."""
    gray = to_gray(img)
    b, br = blur_score(gray), brightness(gray)
    return {"blur": b, "brightness": br, "quality": quality_score(b, br, blur_ref), "phash": phash(img)}


def degrade(img: Image.Image, kind: str, rng: np.random.Generator) -> Image.Image:
    """Apply one degradation: blur, dark, bright or noise."""
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(2.0, 4.0))))
    if kind == "dark":
        return ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.15, 0.35)))
    if kind == "bright":
        return ImageEnhance.Brightness(img).enhance(float(rng.uniform(1.8, 2.5)))
    if kind == "noise":
        arr = np.asarray(img, dtype=np.float64) + rng.normal(0.0, 25.0, size=np.asarray(img).shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    raise ValueError(f"unknown degradation {kind!r} (expected blur, dark, bright or noise)")


def fix_exposure(img: Image.Image) -> Image.Image:
    """Gamma-correct so mean brightness moves to 0.5."""
    m = float(np.clip(brightness(to_gray(img)), 0.01, 0.99))
    gamma = np.log(0.5) / np.log(m)
    lut = [int(round(255 * (i / 255) ** gamma)) for i in range(256)]
    return img.point(lut * len(img.getbands()))
