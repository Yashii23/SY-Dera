"""
Image preprocessing for the image-quality CNN.

This single module is used BOTH by the training pipeline (Backend/ml/image_quality)
and by the backend service, so the model always sees images prepared the same way.

Pipeline: bytes -> decode -> EXIF orientation -> RGB -> resize to 224x224
(whole image, Lanczos) -> float32 array in the 0..255 range.
Pixel scaling to [0, 1] is done INSIDE the model (a Rescaling layer), so it cannot
be applied inconsistently.

This is completely separate from the eczema model's preprocessing.
"""
from __future__ import annotations

import io
from typing import Tuple

from PIL import Image, ImageOps

QUALITY_INPUT_SIZE: Tuple[int, int] = (224, 224)  # (width, height)


class QualityImageError(ValueError):
    """The image cannot be decoded or prepared for the quality model."""


def decode_rgb(image_bytes: bytes) -> Image.Image:
    """Decode image bytes into an RGB Pillow image with EXIF orientation applied."""
    if not image_bytes:
        raise QualityImageError("Image data is empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGBA").convert("RGB") if "A" in img.getbands() else img.convert("RGB")
            return img.copy()
    except QualityImageError:
        raise
    except Exception as exc:
        raise QualityImageError(f"Could not decode image: {exc}") from exc


def resize_for_quality_model(image: Image.Image) -> Image.Image:
    """Resize the whole image (no crop) to the quality model's input size."""
    if image.size == QUALITY_INPUT_SIZE:
        return image
    return image.resize(QUALITY_INPUT_SIZE, resample=Image.Resampling.LANCZOS)


def image_to_array(image: Image.Image):
    """RGB Pillow image (already resized) -> float32 array (224, 224, 3), values 0..255."""
    import numpy as np  # lazy: not needed unless the model is used

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.shape != (QUALITY_INPUT_SIZE[1], QUALITY_INPUT_SIZE[0], 3):
        raise QualityImageError(f"Unexpected array shape {arr.shape}")
    return arr


def prepare_batch(image_bytes: bytes):
    """Full inference preprocessing: bytes -> float32 batch (1, 224, 224, 3), values 0..255."""
    image = resize_for_quality_model(decode_rgb(image_bytes))
    return image_to_array(image)[None, ...]
