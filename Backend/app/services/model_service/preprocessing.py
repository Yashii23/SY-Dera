"""
Explicit, configuration-driven image preprocessing for image classification models.

DESIGN PRINCIPLES
-----------------
* Nothing in this module chooses a preprocessing method. Every parameter must be
  supplied explicitly through a `PreprocessingConfig`; there are no defaults.
* The enumerations below list *candidate* options so that they can be evaluated
  empirically. Their presence does not imply that any of them was used to train
  a particular model.
* Stages that only need Pillow (decode, colour conversion, EXIF orientation,
  aspect-ratio crop, Pillow resize, scaling formulas) work without NumPy or
  TensorFlow. Producing the final model input array requires NumPy, and the
  TensorFlow resize backend requires TensorFlow; both are imported lazily.

PIPELINE ORDER
--------------
    bytes -> decode -> (optional EXIF transpose) -> RGB
          -> (optional centre crop to target aspect ratio) -> resize
          -> float32 -> scaling -> add batch dimension -> (1, H, W, 3)
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

from PIL import Image, ImageOps


class PreprocessingError(ValueError):
    """Raised when an image cannot be preprocessed."""


class PreprocessingNotConfiguredError(RuntimeError):
    """Raised when preprocessing is requested but no configuration has been declared."""


class InvalidPreprocessingConfigError(ValueError):
    """Raised when a preprocessing configuration is incomplete or contains unknown values."""


class MissingDependencyError(RuntimeError):
    """Raised when an optional dependency (NumPy / TensorFlow) is required but not installed."""


class ScalingMode(str, Enum):
    """Candidate pixel-scaling formulas applied after resizing (input range 0..255)."""

    MOBILENET_V2 = "mobilenet_v2"  # x / 127.5 - 1  -> [-1, 1]
    UNIT_INTERVAL = "unit_interval"  # x / 255       -> [0, 1]
    RAW_0_255 = "raw_0_255"  # x             -> [0, 255]


class ResizeBackend(str, Enum):
    """Library performing the resize. Backends differ (e.g. Pillow antialiases on downscale)."""

    TENSORFLOW = "tensorflow"  # tf.image.resize(antialias=False)
    PILLOW = "pillow"  # PIL.Image.resize


class ResizeInterpolation(str, Enum):
    BILINEAR = "bilinear"
    NEAREST = "nearest"
    BICUBIC = "bicubic"


class CropMode(str, Enum):
    STRETCH = "stretch"  # resize directly, aspect ratio not preserved
    CENTER_CROP_TO_ASPECT = "center_crop_to_aspect"  # centre crop to target aspect, then resize


# Linear scaling formulas: scaled = pixel * multiplier + offset
SCALING_FORMULAS: Dict[ScalingMode, Tuple[float, float]] = {
    ScalingMode.MOBILENET_V2: (1.0 / 127.5, -1.0),
    ScalingMode.UNIT_INTERVAL: (1.0 / 255.0, 0.0),
    ScalingMode.RAW_0_255: (1.0, 0.0),
}

_PIL_RESAMPLE = {
    ResizeInterpolation.BILINEAR: Image.Resampling.BILINEAR,
    ResizeInterpolation.NEAREST: Image.Resampling.NEAREST,
    ResizeInterpolation.BICUBIC: Image.Resampling.BICUBIC,
}

REQUIRED_CONFIG_KEYS = (
    "target_height",
    "target_width",
    "resize_backend",
    "interpolation",
    "crop_mode",
    "scaling",
    "apply_exif_transpose",
)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Fully explicit preprocessing configuration. All fields are mandatory."""

    target_height: int
    target_width: int
    resize_backend: ResizeBackend
    interpolation: ResizeInterpolation
    crop_mode: CropMode
    scaling: ScalingMode
    apply_exif_transpose: bool

    def __post_init__(self) -> None:
        for name in ("target_height", "target_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise InvalidPreprocessingConfigError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(self.apply_exif_transpose, bool):
            raise InvalidPreprocessingConfigError("apply_exif_transpose must be a boolean")

    @property
    def id(self) -> str:
        """Deterministic, human-readable identifier of this configuration."""
        return (
            f"{self.scaling.value}"
            f"|{self.resize_backend.value}-{self.interpolation.value}"
            f"|{self.crop_mode.value}"
            f"|{self.target_height}x{self.target_width}"
            f"|exif={'1' if self.apply_exif_transpose else '0'}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_height": self.target_height,
            "target_width": self.target_width,
            "resize_backend": self.resize_backend.value,
            "interpolation": self.interpolation.value,
            "crop_mode": self.crop_mode.value,
            "scaling": self.scaling.value,
            "apply_exif_transpose": self.apply_exif_transpose,
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "PreprocessingConfig":
        """
        Strictly parse a configuration mapping.

        Raises:
            PreprocessingNotConfiguredError: if `data` is None (not yet declared).
            InvalidPreprocessingConfigError: if keys are missing/unknown or values invalid.
        """
        if data is None:
            raise PreprocessingNotConfiguredError(
                "Image preprocessing is not configured. It must be declared explicitly "
                "after empirical validation; no default is assumed."
            )
        if not isinstance(data, Mapping):
            raise InvalidPreprocessingConfigError("Preprocessing configuration must be a mapping")

        missing = [k for k in REQUIRED_CONFIG_KEYS if k not in data]
        unknown = [k for k in data if k not in REQUIRED_CONFIG_KEYS]
        if missing or unknown:
            raise InvalidPreprocessingConfigError(
                f"Invalid preprocessing configuration (missing={missing}, unknown={unknown})"
            )

        try:
            return cls(
                target_height=data["target_height"],
                target_width=data["target_width"],
                resize_backend=ResizeBackend(data["resize_backend"]),
                interpolation=ResizeInterpolation(data["interpolation"]),
                crop_mode=CropMode(data["crop_mode"]),
                scaling=ScalingMode(data["scaling"]),
                apply_exif_transpose=data["apply_exif_transpose"],
            )
        except ValueError as exc:
            if isinstance(exc, InvalidPreprocessingConfigError):
                raise
            raise InvalidPreprocessingConfigError(f"Invalid preprocessing value: {exc}") from exc


# ---------------------------------------------------------------------------
# Pillow-only stages
# ---------------------------------------------------------------------------


def decode_to_rgb(image_bytes: bytes, apply_exif_transpose: bool) -> Image.Image:
    """Decode image bytes into a fully loaded 8-bit RGB Pillow image."""
    if not image_bytes:
        raise PreprocessingError("Image data is empty.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            if apply_exif_transpose:
                img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                # Drop the alpha channel without compositing (colour values are kept as stored),
                # consistent with decoding to 3 channels in TensorFlow / Keras loaders.
                img = img.convert("RGBA").convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")
            return img.copy()
    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(f"Could not decode image: {exc}") from exc


def compute_aspect_crop_box(
    width: int, height: int, target_height: int, target_width: int
) -> Tuple[int, int, int, int]:
    """
    Centre crop box (left, upper, right, lower) with the target aspect ratio.

    Intended to follow the arithmetic of Keras' `crop_to_aspect_ratio` option.
    Exact equivalence with the TensorFlow implementation must be confirmed by the
    parity tests before this mode is used in production.
    """
    crop_height = int(float(width * target_height) / target_width)
    crop_height = max(min(height, crop_height), 1)
    crop_width = int(float(height * target_width) / target_height)
    crop_width = max(min(width, crop_width), 1)
    top = int(float(height - crop_height) / 2)
    left = int(float(width - crop_width) / 2)
    return left, top, left + crop_width, top + crop_height


def apply_crop(image: Image.Image, config: PreprocessingConfig) -> Image.Image:
    if config.crop_mode is CropMode.STRETCH:
        return image
    box = compute_aspect_crop_box(image.width, image.height, config.target_height, config.target_width)
    return image.crop(box)


def resize_with_pillow(image: Image.Image, config: PreprocessingConfig) -> Image.Image:
    return image.resize(
        (config.target_width, config.target_height),
        resample=_PIL_RESAMPLE[config.interpolation],
    )


def scale_value(value: float, mode: ScalingMode) -> float:
    """Apply the scaling formula to a single pixel value (used for testing and documentation)."""
    multiplier, offset = SCALING_FORMULAS[ScalingMode(mode)]
    return value * multiplier + offset


def prepare_image(image_bytes: bytes, config: PreprocessingConfig) -> Image.Image:
    """Decode, orient, convert to RGB and (optionally) crop. Resize/scaling happen later."""
    image = decode_to_rgb(image_bytes, config.apply_exif_transpose)
    return apply_crop(image, config)


# ---------------------------------------------------------------------------
# Stages requiring NumPy (and TensorFlow for the TensorFlow resize backend)
# ---------------------------------------------------------------------------


def _import_numpy():
    try:
        import numpy as np  # noqa: WPS433 (lazy import by design)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError("NumPy is required to build model input arrays.") from exc
    return np


def _import_tensorflow():
    try:
        import tensorflow as tf  # noqa: WPS433 (lazy import by design)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError(
            "TensorFlow is required for the 'tensorflow' resize backend."
        ) from exc
    return tf


def image_to_model_input(image: Image.Image, config: PreprocessingConfig):
    """
    Resize and scale a prepared RGB image into a float32 array of shape (1, H, W, 3).
    """
    np = _import_numpy()

    if config.resize_backend is ResizeBackend.PILLOW:
        resized = resize_with_pillow(image, config)
        array = np.asarray(resized, dtype=np.float32)
    elif config.resize_backend is ResizeBackend.TENSORFLOW:
        tf = _import_tensorflow()
        pixels = np.asarray(image, dtype=np.uint8)
        resized = tf.image.resize(
            pixels,
            (config.target_height, config.target_width),
            method=config.interpolation.value,
            antialias=False,
        )
        array = np.asarray(resized, dtype=np.float32)
    else:  # pragma: no cover - enum is exhaustive
        raise InvalidPreprocessingConfigError(f"Unsupported resize backend {config.resize_backend}")

    if array.shape != (config.target_height, config.target_width, 3):
        raise PreprocessingError(f"Unexpected resized shape {array.shape}")

    multiplier, offset = SCALING_FORMULAS[config.scaling]
    array = array * np.float32(multiplier) + np.float32(offset)
    return array[np.newaxis, ...].astype(np.float32, copy=False)


def preprocess_image_bytes(image_bytes: bytes, config: PreprocessingConfig):
    """Full pipeline: raw upload bytes -> float32 array of shape (1, H, W, 3)."""
    if config is None:
        raise PreprocessingNotConfiguredError("Preprocessing configuration is required.")
    return image_to_model_input(prepare_image(image_bytes, config), config)
