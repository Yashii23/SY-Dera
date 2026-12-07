"""
DEVELOPMENT-ONLY experimental model preview.

Purpose
-------
Allow developers to see what the trained MobileNetV2 model outputs for an uploaded
image while the model is still unvalidated. This module is deliberately separate
from the production path:

* It does NOT use or modify the production gate, the model manifest's
  `preprocessing` (which stays null), or the inference factory.
* It never creates assessment records and is never used by POST /assessments/analyze.
* It is disabled unless EXPERIMENTAL_MODEL_PREVIEW_ENABLED is true, and it is always
  refused when APP_ENV or AI_SERVICE_TYPE indicates production.

The preprocessing below is the CURRENT CANDIDATE selected for experimental testing
only. It has NOT been confirmed to match the original training pipeline.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas.assessment import PredictionLabel
from app.services.model_service.keras_service import KerasInferenceService, interpret_raw_output
from app.services.model_service.model_gate import ModelManifest, load_manifest, sha256_file
from app.services.model_service.preprocessing import (
    MissingDependencyError,
    CropMode,
    PreprocessingConfig,
    ResizeBackend,
    ResizeInterpolation,
    ScalingMode,
)

logger = logging.getLogger("sy_dera.experimental_preview")

EXPERIMENTAL_WARNING = "Experimental result. Not clinically validated. Not a medical diagnosis."

# Candidate preprocessing for EXPERIMENTAL TESTING ONLY (not confirmed as original).
CANDIDATE_PREPROCESSING = PreprocessingConfig(
    target_height=224,
    target_width=224,
    resize_backend=ResizeBackend.TENSORFLOW,
    interpolation=ResizeInterpolation.BILINEAR,
    crop_mode=CropMode.STRETCH,
    scaling=ScalingMode.MOBILENET_V2,
    apply_exif_transpose=False,
)
CANDIDATE_PREPROCESSING_STATUS = "candidate_not_confirmed_against_original_training_pipeline"

INDICATED = "eczema_training_class_indicated"
NOT_INDICATED = "eczema_training_class_not_indicated"

LIMITATIONS: List[str] = [
    "Experimental output for development testing only; not clinically validated and not a diagnosis.",
    "The decision threshold is provisional.",
    "The image preprocessing is a candidate and has not been confirmed against the original training pipeline.",
    "The available dataset is incomplete and patient-level separation has not been independently verified.",
    "The model separates the SkinDisNet 'Eczema (EC)' class from other dataset labels "
    "(including atopic and contact dermatitis); it was not trained to distinguish eczema from healthy skin.",
    "This result is not saved and is not part of assessment history.",
]

_PRODUCTION_VALUES = {"production", "prod"}


class ExperimentalPreviewUnavailable(RuntimeError):
    """The experimental preview cannot run (missing dependency, model file or integrity check)."""


def production_block_reason() -> Optional[str]:
    """Return a reason string if the current configuration is production, else None."""
    if (settings.APP_ENV or "").strip().lower() in _PRODUCTION_VALUES:
        return "APP_ENV is production"
    if (settings.AI_SERVICE_TYPE or "").strip().lower() == "production":
        return "AI_SERVICE_TYPE is production"
    return None


def preview_status() -> Dict[str, Any]:
    """Whether the experimental preview is available, without loading anything."""
    if not settings.EXPERIMENTAL_MODEL_PREVIEW_ENABLED:
        return {"enabled": False, "reason": "disabled"}
    reason = production_block_reason()
    if reason:
        return {"enabled": False, "reason": f"refused in production ({reason})"}
    return {"enabled": True, "reason": None, "warning": EXPERIMENTAL_WARNING}


@dataclass
class _LoadedPreview:
    model_path: Path
    manifest: ModelManifest
    service: KerasInferenceService


_lock = threading.Lock()
_cached: Optional[_LoadedPreview] = None


def reset_cache() -> None:
    """Drop the cached model (used by tests)."""
    global _cached
    with _lock:
        _cached = None


def _load(model_path: Path) -> _LoadedPreview:
    manifest = load_manifest(settings.MODEL_MANIFEST_PATH)

    if not model_path.is_file():
        raise ExperimentalPreviewUnavailable(f"Model file not found at '{model_path}'.")
    if model_path.name != manifest.model_file:
        raise ExperimentalPreviewUnavailable(
            f"Model file '{model_path.name}' is not the manifest model '{manifest.model_file}'."
        )
    if sha256_file(model_path) != manifest.model_sha256:
        raise ExperimentalPreviewUnavailable("Model file SHA-256 does not match the model manifest.")

    try:
        service = KerasInferenceService(model_path, manifest, CANDIDATE_PREPROCESSING)
    except MissingDependencyError:
        raise  # reported separately: Keras/TensorFlow/NumPy not installed
    except Exception as exc:  # corrupt file, incompatible Keras version, shape mismatch, ...
        raise ExperimentalPreviewUnavailable(
            f"Model could not be loaded ({type(exc).__name__})."
        ) from exc
    logger.warning(
        "EXPERIMENTAL model preview loaded (%s). Development use only; not clinically validated.",
        manifest.model_name,
    )
    return _LoadedPreview(model_path=model_path, manifest=manifest, service=service)


def get_loaded_preview() -> _LoadedPreview:
    """Load (once) and return the experimental model. Thread-safe."""
    global _cached
    model_path = Path(settings.EXPERIMENTAL_MODEL_PATH).resolve()
    with _lock:
        if _cached is None or _cached.model_path != model_path:
            _cached = _load(model_path)
        return _cached


def build_preview_response(raw_output: float, loaded: _LoadedPreview) -> Dict[str, Any]:
    manifest = loaded.manifest
    label = interpret_raw_output(raw_output, manifest.threshold)
    return {
        "experimental": True,
        "clinically_validated": False,
        "saved": False,
        "warning": EXPERIMENTAL_WARNING,
        "model_name": manifest.model_name,
        "model_version": manifest.model_version,
        "model_sha256": manifest.model_sha256,
        "raw_output": float(raw_output),
        "raw_output_semantics": manifest.output_semantics,
        "decision_rule": manifest.decision_rule,
        "provisional_threshold": manifest.threshold,
        "threshold_status": manifest.threshold_status,
        "provisional_training_class_indication": (
            INDICATED if label is PredictionLabel.ECZEMA_CLASS_INDICATED else NOT_INDICATED
        ),
        "preprocessing_id": CANDIDATE_PREPROCESSING.id,
        "preprocessing": CANDIDATE_PREPROCESSING.to_dict(),
        "preprocessing_status": CANDIDATE_PREPROCESSING_STATUS,
        "limitations": list(LIMITATIONS),
    }


async def run_preview(image_bytes: bytes) -> Dict[str, Any]:
    """Load the model if needed, run one prediction, and build the response."""
    loaded = await asyncio.to_thread(get_loaded_preview)
    raw_output = await asyncio.to_thread(loaded.service.predict_raw, image_bytes)
    return build_preview_response(raw_output, loaded)
