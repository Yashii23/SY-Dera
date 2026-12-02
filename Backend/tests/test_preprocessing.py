"""
Tests for the explicit preprocessing module.

These tests verify mechanics only (strict configuration parsing, decoding, colour
conversion, EXIF handling, crop arithmetic and scaling formulas). They do not select,
rank or recommend any preprocessing option, and they never run a model.
"""
import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app.services.model_service.preprocessing import (
    REQUIRED_CONFIG_KEYS,
    SCALING_FORMULAS,
    CropMode,
    InvalidPreprocessingConfigError,
    MissingDependencyError,
    PreprocessingConfig,
    PreprocessingError,
    PreprocessingNotConfiguredError,
    ResizeBackend,
    ResizeInterpolation,
    ScalingMode,
    apply_crop,
    compute_aspect_crop_box,
    decode_to_rgb,
    preprocess_image_bytes,
    prepare_image,
    resize_with_pillow,
    scale_value,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "models" / "model_manifest.json"


def _config_dict(**overrides):
    """A syntactically valid configuration used ONLY to exercise mechanics (not a selection)."""
    base = {
        "target_height": 224,
        "target_width": 224,
        "resize_backend": "pillow",
        "interpolation": "bilinear",
        "crop_mode": "stretch",
        "scaling": "unit_interval",
        "apply_exif_transpose": False,
    }
    base.update(overrides)
    return base


def _image_bytes(mode="RGB", size=(64, 32), fmt="PNG", color=None, exif=None) -> bytes:
    if color is None:
        color = {"RGB": (10, 20, 30), "RGBA": (10, 20, 30, 128), "L": 77, "P": 3}.get(mode, 0)
    img = Image.new(mode, size, color=color)
    buf = io.BytesIO()
    kwargs = {"exif": exif} if exif is not None else {}
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Configuration: explicit and strict
# ---------------------------------------------------------------------------


def test_none_configuration_is_not_configured():
    with pytest.raises(PreprocessingNotConfiguredError):
        PreprocessingConfig.from_dict(None)


def test_repository_manifest_leaves_preprocessing_unconfigured():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["preprocessing"] is None
    assert manifest["preprocessing_status"] == "unvalidated"
    with pytest.raises(PreprocessingNotConfiguredError):
        PreprocessingConfig.from_dict(manifest["preprocessing"])


@pytest.mark.parametrize("missing_key", REQUIRED_CONFIG_KEYS)
def test_every_key_is_required(missing_key):
    data = _config_dict()
    del data[missing_key]
    with pytest.raises(InvalidPreprocessingConfigError):
        PreprocessingConfig.from_dict(data)


def test_unknown_keys_are_rejected():
    with pytest.raises(InvalidPreprocessingConfigError):
        PreprocessingConfig.from_dict(_config_dict(mean=[0.5, 0.5, 0.5]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("scaling", "imagenet_caffe"),
        ("resize_backend", "opencv"),
        ("interpolation", "lanczos"),
        ("crop_mode", "pad"),
        ("target_height", 0),
        ("target_width", -1),
        ("target_height", "224"),
        ("target_width", True),
        ("apply_exif_transpose", "yes"),
    ],
)
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(InvalidPreprocessingConfigError):
        PreprocessingConfig.from_dict(_config_dict(**{field: value}))


def test_non_mapping_configuration_is_rejected():
    with pytest.raises(InvalidPreprocessingConfigError):
        PreprocessingConfig.from_dict(["unit_interval"])


def test_round_trip_and_deterministic_id():
    data = _config_dict()
    config = PreprocessingConfig.from_dict(data)
    assert config.to_dict() == data
    assert PreprocessingConfig.from_dict(config.to_dict()) == config
    assert config.id == PreprocessingConfig.from_dict(dict(data)).id


def test_ids_differ_for_every_option():
    variants = [
        _config_dict(scaling=s.value) for s in ScalingMode
    ] + [
        _config_dict(resize_backend=b.value) for b in ResizeBackend
    ] + [
        _config_dict(interpolation=i.value) for i in ResizeInterpolation
    ] + [
        _config_dict(crop_mode=c.value) for c in CropMode
    ] + [_config_dict(apply_exif_transpose=True)]
    ids = {PreprocessingConfig.from_dict(v).id for v in variants}
    # 3 scalings + 1 extra backend + 2 extra interpolations + 1 extra crop + 1 exif variant
    assert len(ids) == 8


def test_preprocess_requires_configuration():
    with pytest.raises(PreprocessingNotConfiguredError):
        preprocess_image_bytes(_image_bytes(), None)


# ---------------------------------------------------------------------------
# Scaling formulas
# ---------------------------------------------------------------------------


def test_every_scaling_mode_has_a_formula():
    assert set(SCALING_FORMULAS) == set(ScalingMode)


@pytest.mark.parametrize(
    "mode,pixel,expected",
    [
        (ScalingMode.MOBILENET_V2, 0.0, -1.0),
        (ScalingMode.MOBILENET_V2, 127.5, 0.0),
        (ScalingMode.MOBILENET_V2, 255.0, 1.0),
        (ScalingMode.UNIT_INTERVAL, 0.0, 0.0),
        (ScalingMode.UNIT_INTERVAL, 255.0, 1.0),
        (ScalingMode.RAW_0_255, 0.0, 0.0),
        (ScalingMode.RAW_0_255, 255.0, 255.0),
    ],
)
def test_scaling_formulas(mode, pixel, expected):
    assert scale_value(pixel, mode) == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# Decoding and colour conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,fmt", [("RGB", "JPEG"), ("RGB", "PNG"), ("RGBA", "PNG"), ("L", "PNG"), ("P", "PNG")])
def test_decode_always_returns_rgb(mode, fmt):
    img = decode_to_rgb(_image_bytes(mode=mode, fmt=fmt), apply_exif_transpose=False)
    assert img.mode == "RGB"
    assert img.size == (64, 32)


def test_decode_webp_returns_rgb():
    try:
        data = _image_bytes(fmt="WEBP")
    except (KeyError, OSError):
        pytest.skip("Pillow built without WebP support")
    assert decode_to_rgb(data, apply_exif_transpose=False).mode == "RGB"


def test_rgba_alpha_is_dropped_without_compositing():
    img = decode_to_rgb(_image_bytes(mode="RGBA", color=(10, 20, 30, 0)), apply_exif_transpose=False)
    assert img.getpixel((0, 0)) == (10, 20, 30)


def test_grayscale_is_replicated_to_three_channels():
    img = decode_to_rgb(_image_bytes(mode="L", color=77), apply_exif_transpose=False)
    assert img.getpixel((0, 0)) == (77, 77, 77)


@pytest.mark.parametrize("data", [b"", b"not an image at all"])
def test_invalid_image_bytes_raise(data):
    with pytest.raises(PreprocessingError):
        decode_to_rgb(data, apply_exif_transpose=False)


def test_exif_orientation_is_applied_only_when_configured():
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW
    data = _image_bytes(size=(40, 20), fmt="JPEG", exif=exif)
    assert decode_to_rgb(data, apply_exif_transpose=False).size == (40, 20)
    assert decode_to_rgb(data, apply_exif_transpose=True).size == (20, 40)


# ---------------------------------------------------------------------------
# Crop and resize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "size,expected_box",
    [
        ((400, 200), (100, 0, 300, 200)),  # landscape -> centred square
        ((200, 400), (0, 100, 200, 300)),  # portrait  -> centred square
        ((300, 300), (0, 0, 300, 300)),  # already square
        ((401, 200), (100, 0, 300, 200)),  # odd width floors the offset
    ],
)
def test_aspect_crop_box_square_target(size, expected_box):
    assert compute_aspect_crop_box(size[0], size[1], 224, 224) == expected_box


def test_aspect_crop_box_non_square_target():
    # 2:1 target from a 300x300 image -> 300x150 centred box
    assert compute_aspect_crop_box(300, 300, 100, 200) == (0, 75, 300, 225)


def test_stretch_mode_does_not_crop():
    config = PreprocessingConfig.from_dict(_config_dict(crop_mode="stretch"))
    img = Image.new("RGB", (400, 200))
    assert apply_crop(img, config).size == (400, 200)


def test_center_crop_mode_crops_to_aspect():
    config = PreprocessingConfig.from_dict(_config_dict(crop_mode="center_crop_to_aspect"))
    img = Image.new("RGB", (400, 200))
    assert apply_crop(img, config).size == (200, 200)


def test_prepare_image_then_pillow_resize_gives_target_size():
    config = PreprocessingConfig.from_dict(_config_dict(target_height=224, target_width=224))
    prepared = prepare_image(_image_bytes(size=(640, 480), fmt="JPEG"), config)
    assert resize_with_pillow(prepared, config).size == (224, 224)


# ---------------------------------------------------------------------------
# Stages that require optional dependencies
# ---------------------------------------------------------------------------


@pytest.mark.skipif(HAS_NUMPY, reason="Only meaningful when NumPy is not installed")
def test_model_input_without_numpy_raises_clear_error():
    config = PreprocessingConfig.from_dict(_config_dict())
    with pytest.raises(MissingDependencyError):
        preprocess_image_bytes(_image_bytes(), config)


@pytest.mark.skipif(HAS_TENSORFLOW, reason="Only meaningful when TensorFlow is not installed")
def test_tensorflow_backend_without_tensorflow_raises_clear_error():
    config = PreprocessingConfig.from_dict(_config_dict(resize_backend="tensorflow"))
    with pytest.raises(MissingDependencyError):
        preprocess_image_bytes(_image_bytes(), config)


@pytest.mark.skipif(not HAS_NUMPY, reason="NumPy not installed (installed in Phase 2)")
@pytest.mark.parametrize(
    "scaling,low,high",
    [("mobilenet_v2", -1.0, 1.0), ("unit_interval", 0.0, 1.0), ("raw_0_255", 0.0, 255.0)],
)
def test_model_input_shape_dtype_and_range_pillow(scaling, low, high):
    import numpy as np

    config = PreprocessingConfig.from_dict(_config_dict(scaling=scaling))
    gradient = Image.linear_gradient("L").convert("RGB")  # values 0..255
    buf = io.BytesIO()
    gradient.save(buf, format="PNG")
    batch = preprocess_image_bytes(buf.getvalue(), config)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert batch.min() >= low - 1e-6
    assert batch.max() <= high + 1e-6


@pytest.mark.skipif(not HAS_TENSORFLOW, reason="TensorFlow not installed (installed in Phase 2)")
def test_model_input_shape_tensorflow_backend():
    config = PreprocessingConfig.from_dict(_config_dict(resize_backend="tensorflow"))
    batch = preprocess_image_bytes(_image_bytes(size=(640, 480), fmt="JPEG"), config)
    assert batch.shape == (1, 224, 224, 3)
