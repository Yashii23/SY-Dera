"""
Keras image-classifier inference service (binary MobileNetV2 eczema-class model).

SAFETY AND HONESTY RULES ENFORCED HERE
--------------------------------------
* Constructed only from an *allowed* production-gate decision (validated
  preprocessing, matching model hash, accepted validation report).
* Returns the unmodified model output together with its declared semantics and
  the threshold rule from the manifest. No severity, no confidence score and no
  clinical indicators are produced, because the model does not provide them.
* No accuracy or performance figures are reported to users.
* TensorFlow / Keras / NumPy are imported lazily so the rest of the application
  (and the mock service) runs without them.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
from pathlib import Path
from typing import Any, Dict, List

from app.schemas.assessment import AIAnalysisResult, PredictionLabel
from app.services.model_service.base import BaseInferenceService
from app.services.model_service.model_gate import GateDecision, ModelGateError, ModelManifest
from app.services.model_service.preprocessing import (
    MissingDependencyError,
    PreprocessingConfig,
    preprocess_image_bytes,
)

logger = logging.getLogger("sy_dera.keras_service")

EXPERIMENTAL_DISCLAIMER = (
    "EXPERIMENTAL IMAGE CLASSIFIER - ACADEMIC RESEARCH PROTOTYPE. "
    "NOT A CLINICAL OR MEDICAL DIAGNOSIS. The result may be incorrect. "
    "Consult a qualified dermatologist or healthcare professional about any skin concern."
)

GENERAL_GUIDANCE: List[str] = [
    "This result comes from an experimental image classifier and should not be used to make health decisions.",
    "Gentle, fragrance-free moisturisers and avoiding known irritants are common general skin-care practices.",
    "If symptoms persist, spread, worsen, or cause discomfort, seek evaluation from a qualified dermatologist or healthcare professional.",
]

_SCOPE_NOTE = (
    "The model's training 'Eczema' class covers only one diagnosis category of its dataset; "
    "atopic dermatitis and contact dermatitis were labelled as non-eczema, and the model "
    "was not trained on healthy skin."
)


class InvalidModelOutputError(RuntimeError):
    """Raised when the model returns an output outside the expected sigmoid range."""


def interpret_raw_output(raw_output: float, threshold: float) -> PredictionLabel:
    """
    Apply the manifest decision rule `eczema_class_indicated when raw_output < threshold`.

    `raw_output` is the model's sigmoid output (declared semantics: P(non_eczema)).
    A value exactly equal to the threshold is NOT indicated.
    """
    if not isinstance(raw_output, (int, float)) or isinstance(raw_output, bool):
        raise InvalidModelOutputError(f"Model output must be numeric, got {type(raw_output).__name__}")
    if not math.isfinite(raw_output) or not 0.0 <= raw_output <= 1.0:
        raise InvalidModelOutputError(f"Model output {raw_output!r} is outside the sigmoid range [0, 1]")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Threshold {threshold!r} must be strictly between 0 and 1")
    if raw_output < threshold:
        return PredictionLabel.ECZEMA_CLASS_INDICATED
    return PredictionLabel.NOT_INDICATED


def build_observations(label: PredictionLabel) -> str:
    if label is PredictionLabel.ECZEMA_CLASS_INDICATED:
        lead = (
            "The experimental image classifier's output fell on the side of its decision threshold "
            "associated with its training 'Eczema' class. This is not a diagnosis."
        )
    else:
        lead = (
            "The experimental image classifier's output did not fall on the side of its decision "
            "threshold associated with its training 'Eczema' class. This does not rule out eczema "
            "or any other skin condition."
        )
    return f"{lead} {_SCOPE_NOTE}"


def build_analysis_result(
    raw_output: float,
    manifest: ModelManifest,
    preprocessing_id: str,
) -> AIAnalysisResult:
    """Convert a raw model output into an AIAnalysisResult without inventing any additional values."""
    label = interpret_raw_output(raw_output, manifest.threshold)
    return AIAnalysisResult(
        is_mock=False,
        disclaimer=EXPERIMENTAL_DISCLAIMER,
        overall_severity=None,
        confidence_score=None,
        indicators=[],
        observations=build_observations(label),
        suggested_general_guidance=list(GENERAL_GUIDANCE),
        prediction_label=label,
        model_raw_output=float(raw_output),
        model_output_semantics=manifest.output_semantics,
        decision_threshold=manifest.threshold,
        model_name=manifest.model_name,
        model_version=manifest.model_version,
        preprocessing_id=preprocessing_id,
    )


def _import_keras():
    try:
        import keras  # noqa: WPS433 (lazy import by design)
    except ImportError as exc:
        raise MissingDependencyError(
            "Keras/TensorFlow are not installed. Install requirements-ml.txt in a "
            "TensorFlow-compatible Python environment to enable production inference."
        ) from exc
    return keras


def _import_numpy():
    try:
        import numpy as np  # noqa: WPS433
    except ImportError as exc:
        raise MissingDependencyError("NumPy is required for production inference.") from exc
    return np


class KerasInferenceService(BaseInferenceService):
    """Binary image classifier backed by a Keras `.keras` model file."""

    def __init__(
        self,
        model_path: Path,
        manifest: ModelManifest,
        preprocessing: PreprocessingConfig,
    ):
        if preprocessing is None:
            raise ModelGateError(["Preprocessing configuration is required"])

        keras = _import_keras()
        self._np = _import_numpy()
        self.manifest = manifest
        self.preprocessing = preprocessing
        self.model_path = Path(model_path)
        self._lock = threading.Lock()

        logger.info("Loading Keras model '%s' from %s", manifest.model_name, self.model_path)
        self._model = keras.saving.load_model(str(self.model_path), compile=False)
        self._verify_model_signature()
        logger.info(
            "Keras model loaded (preprocessing=%s, threshold=%s [%s])",
            preprocessing.id,
            manifest.threshold,
            manifest.threshold_status,
        )

    @classmethod
    def from_gate(cls, decision: GateDecision) -> "KerasInferenceService":
        if not decision.allowed or decision.manifest is None or decision.preprocessing is None:
            raise ModelGateError(decision.reasons or ["Production gate did not allow inference"])
        return cls(decision.model_path, decision.manifest, decision.preprocessing)

    def _verify_model_signature(self) -> None:
        expected_input = (None, *self.manifest.input_shape)
        input_shape = tuple(self._model.input_shape)
        output_shape = tuple(self._model.output_shape)
        if input_shape != expected_input:
            raise ModelGateError([f"Model input shape {input_shape} does not match manifest {expected_input}"])
        if output_shape != (None, 1):
            raise ModelGateError([f"Model output shape {output_shape} is not the expected (None, 1)"])

    def predict_raw(self, image_bytes: bytes) -> float:
        """Synchronously preprocess one image and return the unmodified sigmoid output."""
        batch = preprocess_image_bytes(image_bytes, self.preprocessing)
        with self._lock:
            output = self._model(batch, training=False)
        values = self._np.asarray(output, dtype=self._np.float64)
        if values.shape != (1, 1):
            raise InvalidModelOutputError(f"Unexpected model output shape {values.shape}")
        return float(values[0, 0])

    async def analyze_image(self, image_bytes: bytes, metadata: Dict[str, Any]) -> AIAnalysisResult:
        raw_output = await asyncio.to_thread(self.predict_raw, image_bytes)
        return build_analysis_result(raw_output, self.manifest, self.preprocessing.id)

    def describe(self) -> Dict[str, Any]:
        return {
            "status": "loaded",
            "model_name": self.manifest.model_name,
            "model_version": self.manifest.model_version,
            "output_semantics": self.manifest.output_semantics,
            "decision_threshold": self.manifest.threshold,
            "threshold_status": self.manifest.threshold_status,
            "preprocessing_id": self.preprocessing.id,
        }
