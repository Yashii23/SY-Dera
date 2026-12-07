"""
Realistic, parameterised image degradations for building the synthetic quality dataset.

All functions take/return uint8 RGB numpy arrays and a numpy Generator so every
sample is reproducible. Most operate at the quality model's 224x224 resolution
(the resolution at which quality matters for the downstream 224x224 eczema model).
Low-resolution degradations start from the 512x512 source.

Each degradation returns (image, params) where params records the sub-type and
strength for per-category evaluation.
"""
from __future__ import annotations

import io
from typing import Callable, Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Array = np.ndarray
Params = Dict[str, object]

SIZE = 224


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def to_pil(arr: Array) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def to_arr(img: Image.Image) -> Array:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def luminance(arr: Array) -> Array:
    return arr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def jpeg_roundtrip(arr: Array, quality: int) -> Array:
    buf = io.BytesIO()
    to_pil(arr).save(buf, format="JPEG", quality=int(quality))
    return to_arr(Image.open(io.BytesIO(buf.getvalue())))


def convolve(arr: Array, kernel: Array) -> Array:
    """2D convolution of each channel with a small normalised kernel (edge padding)."""
    kernel = kernel.astype(np.float32)
    kernel /= kernel.sum()
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    src = np.pad(arr.astype(np.float32), ((ph, ph), (pw, pw), (0, 0)), mode="edge")
    out = np.zeros(arr.shape, dtype=np.float32)
    h, w = arr.shape[:2]
    ys, xs = np.nonzero(kernel)
    for y, x in zip(ys, xs):
        out += kernel[y, x] * src[y : y + h, x : x + w]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def add_noise(arr: Array, rng: np.random.Generator, sigma: float) -> Array:
    noisy = arr.astype(np.float32) + rng.normal(0.0, sigma, arr.shape)
    return np.clip(noisy + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# acceptable: original + mild, quality-preserving variation
# ---------------------------------------------------------------------------


def mild_variation(arr: Array, rng: np.random.Generator) -> Tuple[Array, Params]:
    out = arr.astype(np.float32)
    gain = rng.uniform(0.90, 1.10)
    contrast = rng.uniform(0.92, 1.08)
    mean = out.mean()
    out = (out - mean) * contrast + mean * gain
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = add_noise(out, rng, rng.uniform(0.5, 2.5))
    if rng.random() < 0.3:
        out = to_arr(to_pil(out).filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.5))))
    q = int(rng.integers(72, 96))
    out = jpeg_roundtrip(out, q)
    return out, {"subtype": "mild_variation", "gain": round(gain, 3), "contrast": round(contrast, 3), "jpeg_q": q}


# ---------------------------------------------------------------------------
# blurry
# ---------------------------------------------------------------------------


def gaussian_blur(arr, rng):
    sigma = rng.uniform(1.8, 4.5)
    return to_arr(to_pil(arr).filter(ImageFilter.GaussianBlur(sigma))), {"subtype": "gaussian", "sigma": round(sigma, 2)}


def motion_kernel(length: float, angle_deg: float) -> Array:
    size = int(np.ceil(length)) | 1
    scale = 8
    canvas = Image.new("L", (size * scale, size * scale), 0)
    draw = ImageDraw.Draw(canvas)
    c = size * scale / 2
    dx = np.cos(np.radians(angle_deg)) * length * scale / 2
    dy = np.sin(np.radians(angle_deg)) * length * scale / 2
    draw.line([(c - dx, c - dy), (c + dx, c + dy)], fill=255, width=scale)
    kernel = np.asarray(canvas.resize((size, size), Image.Resampling.BOX), dtype=np.float32)
    kernel[kernel < 4] = 0
    return kernel


def motion_blur(arr, rng):
    length = rng.uniform(9, 25)
    angle = rng.uniform(0, 180)
    return convolve(arr, motion_kernel(length, angle)), {"subtype": "motion", "length": round(length, 1), "angle": round(angle, 1)}


def defocus_blur(arr, rng):
    radius = rng.uniform(3.0, 7.0)
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = np.clip(radius + 0.5 - np.sqrt(xx**2 + yy**2), 0, 1).astype(np.float32)
    return convolve(arr, kernel), {"subtype": "defocus", "radius": round(radius, 2)}


# ---------------------------------------------------------------------------
# exposure and lighting
# ---------------------------------------------------------------------------


def underexpose(arr, rng):
    """Low-light capture: strongly reduced exposure, raised noise, slight warm/cool cast."""
    target = rng.uniform(10, 38)  # target mean luminance (0..255)
    gamma = rng.uniform(1.0, 1.8)
    out = (arr.astype(np.float32) / 255.0) ** gamma * 255.0
    out *= target / max(float(luminance(out.astype(np.uint8)).mean()), 1.0)
    cast = rng.uniform(0.85, 1.15, size=3)
    out = np.clip(out * cast, 0, 255).astype(np.uint8)
    out = add_noise(out, rng, rng.uniform(1.5, 5.0))
    return jpeg_roundtrip(out, int(rng.integers(60, 90))), {"subtype": "low_light", "target_mean": round(target, 1), "gamma": round(gamma, 2)}


def overexpose_global(arr, rng):
    """Over-exposure: choose a gain so that a target fraction of pixels is blown out (detail partly kept)."""
    target_clip = rng.uniform(0.30, 0.85)
    lum = luminance(arr)
    # gain such that the (1 - target_clip) luminance quantile maps to ~250
    q = max(float(np.quantile(lum, 1.0 - target_clip)), 1.0)
    gain = float(np.clip(250.0 / q, 1.3, 6.0))
    lift = rng.uniform(0, 25)
    out = np.clip(arr.astype(np.float32) * gain + lift, 0, 255).astype(np.uint8)
    clipped = float((luminance(out) >= 245).mean())
    return out, {"subtype": "global", "gain": round(gain, 2), "lift": round(lift, 1), "clipped_frac": round(clipped, 2)}


def overexpose_flash(arr, rng):
    """Flash / specular glare: large blown-out bloom plus brighter overall exposure."""
    h, w = arr.shape[:2]
    cy, cx = rng.uniform(0.25, 0.75) * h, rng.uniform(0.25, 0.75) * w
    radius = rng.uniform(0.35, 0.6) * min(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    bloom = np.clip(1.0 - dist / radius, 0, 1) ** 0.6
    out = arr.astype(np.float32) * rng.uniform(1.3, 1.8)
    out = out * (1 - bloom[..., None]) + 255.0 * bloom[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "flash_glare", "radius_frac": round(radius / min(h, w), 2)}


def lighting_gradient(arr, rng):
    """Strong one-sided lighting: part of the frame falls into deep shade."""
    h, w = arr.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    proj = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle)
    proj = (proj - proj.min()) / (proj.max() - proj.min())
    low = rng.uniform(0.05, 0.2)
    mask = low + (1 - low) * np.clip(proj * rng.uniform(1.2, 1.8) - 0.1, 0, 1)
    out = arr.astype(np.float32) * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "uneven_gradient", "min_gain": round(low, 2)}


def hard_shadow(arr, rng):
    """A hard cast shadow (e.g. phone or hand) covering a large part of the skin."""
    h, w = arr.shape[:2]
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    pts = [(rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h) for _ in range(5)]
    draw.polygon(pts, fill=255)
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(rng.uniform(2, 6))), dtype=np.float32) / 255.0
    coverage = float(m.mean())
    if coverage < 0.3:  # ensure the shadow is substantial
        m = np.maximum(m, (np.mgrid[0:h, 0:w][1] < w * 0.45).astype(np.float32))
        coverage = float(m.mean())
    gain = rng.uniform(0.12, 0.3)
    out = arr.astype(np.float32) * (1 - m[..., None] * (1 - gain))
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "hard_shadow", "coverage": round(coverage, 2), "shadow_gain": round(gain, 2)}


def low_contrast_haze(arr, rng):
    """Washed-out, flat lighting (haze/fog on the lens or diffuse glare)."""
    amount = rng.uniform(0.55, 0.8)
    grey = rng.uniform(150, 215)
    out = arr.astype(np.float32) * (1 - amount) + grey * amount
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "low_contrast_haze", "amount": round(amount, 2)}


# ---------------------------------------------------------------------------
# low resolution (from the 512x512 source)
# ---------------------------------------------------------------------------


def pixelated(src512, rng):
    small = int(rng.integers(20, 48))
    img = Image.fromarray(src512).resize((small, small), Image.Resampling.BOX)
    return to_arr(img.resize((SIZE, SIZE), Image.Resampling.NEAREST)), {"subtype": "pixelated", "source_px": small}


def blocky_compressed(src512, rng):
    small = int(rng.integers(48, 96))
    q = int(rng.integers(10, 30))
    img = Image.fromarray(src512).resize((small, small), Image.Resampling.BOX)
    img = to_pil(jpeg_roundtrip(to_arr(img), q))
    return to_arr(img.resize((SIZE, SIZE), Image.Resampling.BILINEAR)), {"subtype": "low_res_compressed", "source_px": small, "jpeg_q": q}


# ---------------------------------------------------------------------------
# obstruction
# ---------------------------------------------------------------------------


SKIN_TONES = [
    (255, 219, 172), (241, 194, 125), (224, 172, 105), (198, 134, 66),
    (170, 115, 75), (141, 85, 36), (110, 70, 45), (92, 56, 36),
]


def _soft_mask(draw_fn, rng, h=SIZE, w=SIZE, blur=(1.0, 3.0)) -> Array:
    mask = Image.new("L", (w, h), 0)
    draw_fn(ImageDraw.Draw(mask))
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(rng.uniform(*blur))), dtype=np.float32) / 255.0


def finger_obstruction(arr, rng):
    """A finger or thumb entering the frame, close to the lens (smooth, shaded, out of focus)."""
    h, w = arr.shape[:2]
    width = rng.uniform(0.38, 0.6) * w
    side = rng.integers(0, 4)
    length = rng.uniform(0.75, 1.1)

    def draw(d):
        if side == 0:
            d.rounded_rectangle([w / 2 - width / 2, -w, w / 2 + width / 2, h * length], radius=width / 2, fill=255)
        elif side == 1:
            d.rounded_rectangle([w / 2 - width / 2, h * (1 - length), w / 2 + width / 2, 2 * h], radius=width / 2, fill=255)
        elif side == 2:
            d.rounded_rectangle([-w, h / 2 - width / 2, w * length, h / 2 + width / 2], radius=width / 2, fill=255)
        else:
            d.rounded_rectangle([w * (1 - length), h / 2 - width / 2, 2 * w, h / 2 + width / 2], radius=width / 2, fill=255)

    mask = _soft_mask(draw, rng, blur=(3, 7))
    tone = np.array(SKIN_TONES[int(rng.integers(0, len(SKIN_TONES)))], dtype=np.float32)
    tone *= rng.uniform(0.45, 1.0)  # close to the lens -> often in shadow
    yy, xx = np.mgrid[0:h, 0:w]
    across = (xx / w) if side in (0, 1) else (yy / h)
    shade = 0.55 + 0.45 * np.sin(np.clip(across, 0, 1) * np.pi)  # rounded-finger shading
    finger = tone[None, None, :] * shade[..., None] + rng.normal(0, 2.0, (h, w, 3))
    out = arr.astype(np.float32) * (1 - mask[..., None]) + finger * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "finger", "coverage": round(float(mask.mean()), 2)}


def object_obstruction(arr, rng):
    """Clothing / bandage / object covering a large part of the skin area."""
    h, w = arr.shape[:2]
    x0, y0 = rng.uniform(-0.2, 0.4) * w, rng.uniform(-0.2, 0.4) * h
    x1, y1 = x0 + rng.uniform(0.55, 0.85) * w, y0 + rng.uniform(0.5, 0.85) * h
    mask = _soft_mask(lambda d: d.rectangle([x0, y0, x1, y1], fill=255), rng, blur=(0.5, 2.0))
    base = rng.uniform(20, 235, size=3).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    period = rng.uniform(4, 16)
    stripes = 0.8 + 0.2 * np.sign(np.sin((xx + yy * rng.uniform(-1, 1)) / period))
    texture = base[None, None, :] * stripes[..., None] + rng.normal(0, 6, (h, w, 3))
    out = arr.astype(np.float32) * (1 - mask[..., None]) + texture * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "object", "coverage": round(float(mask.mean()), 2)}


def lens_cover(arr, rng):
    """Dark occlusion from a corner (finger over the lens / phone case edge)."""
    h, w = arr.shape[:2]
    cx, cy = (rng.choice([0, w]), rng.choice([0, h]))
    r = rng.uniform(0.7, 1.05) * w
    mask = _soft_mask(lambda d: d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255), rng, blur=(8, 18))
    darkness = rng.uniform(0.02, 0.15)
    out = arr.astype(np.float32) * (1 - mask[..., None] * (1 - darkness))
    return np.clip(out, 0, 255).astype(np.uint8), {"subtype": "lens_cover", "coverage": round(float(mask.mean()), 2)}


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

# class -> list of (subtype_function, uses_512_source)
DEGRADATIONS: Dict[str, list] = {
    "blurry": [(gaussian_blur, False), (motion_blur, False), (defocus_blur, False)],
    "underexposed": [(underexpose, False)],
    "overexposed": [(overexpose_global, False), (overexpose_flash, False)],
    "poor_lighting": [(lighting_gradient, False), (hard_shadow, False), (low_contrast_haze, False)],
    "low_resolution": [(pixelated, True), (blocky_compressed, True)],
    "obstructed": [(finger_obstruction, False), (object_obstruction, False), (lens_cover, False)],
}


def degrade(label: str, src224: Array, src512: Array, rng: np.random.Generator, subtype_index: int | None = None):
    options = DEGRADATIONS[label]
    idx = int(rng.integers(0, len(options))) if subtype_index is None else subtype_index % len(options)
    fn, uses_512 = options[idx]
    img, params = fn(src512 if uses_512 else src224, rng)
    if label not in ("low_resolution",) and rng.random() < 0.5:
        q = int(rng.integers(75, 95))
        img = jpeg_roundtrip(img, q)
        params = {**params, "jpeg_q": params.get("jpeg_q", q)}
    return img, params
