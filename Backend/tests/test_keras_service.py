"""
Tests for the Keras inference service logic that does not require a model.

`interpret_raw_output` and `build_analysis_result` are pure functions that apply the
manifest decision rule to a given number. The numbers used here are boundary inputs
for that rule; they are not model predictions and are never stored or served.
"""
import importlib.util
import math
from pathlib import Path

import pytest

from app.schemas.assessment import AIAnalysisResult, PredictionLabel
from app.services.model_service.keras_service import (
    EXPERIMENTAL_DISCLAIMER,
    InvalidModelOutputError,
    KerasInferenceService,
    build_analysis_result,
    interpret_raw_output,
)
from app.services.model_service.model_gate import GateDecision, ModelGateError, load_manifest
from app.services.model_service.preprocessing import MissingDependencyError, PreprocessingConfig

HAS_KERAS = importlib.util.find_spec("keras") is not None
REPO_MANIFEST = Path(__file__).resolve().parents[1] / "models" / "model_manifest.json"


@pytest.fixture
def manifest():
    return load_manifest(REPO_MANIFEST)


# ---------------------------------------------------------------------------
# Decision rule: eczema class indicated when raw_output < threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0.0, PredictionLabel.ECZEMA_CLASS_INDICATED),
        (0.5999, PredictionLabel.ECZEMA_CLASS_INDICATED),
        (0.6, PredictionLabel.NOT_INDICATED),  # equality is not indicated
        (0.6001, PredictionLabel.NOT_INDICATED),
        (1.0, PredictionLabel.NOT_INDICATED),
    ],
)
def test_decision_rule_boundaries(raw, expected):
    assert interpret_raw_output(raw, 0.6) is expected


@pytest.mark.parametrize("raw", [math.nan, math.inf, -0.01, 1.01, "0.5", None, True])
def test_invalid_model_outputs_are_rejected(raw):
    with pytest.raises(InvalidModelOutputError):
        interpret_raw_output(raw, 0.6)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.5, 2.0])
def test_invalid_thresholds_are_rejected(threshold):
    with pytest.raises(ValueError):
        interpret_raw_output(0.5, threshold)


def test_decision_uses_manifest_threshold(manifest):
    assert manifest.threshold == 0.6
    assert manifest.decision_rule == "raw_output < threshold"


# ---------------------------------------------------------------------------
# Result construction: nothing invented
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [0.25, 0.75])
def test_result_contains_no_invented_values(manifest, raw):
    result = build_analysis_result(raw, manifest, preprocessing_id="test-id")
    assert isinstance(result, AIAnalysisResult)
    assert result.is_mock is False
    assert result.overall_severity is None
    assert result.confidence_score is None
    assert result.indicators == []
    assert result.model_raw_output == raw  # stored unmodified
    assert result.model_output_semantics == "sigmoid P(non_eczema)"
    assert result.decision_threshold == manifest.threshold
    assert result.model_name == manifest.model_name
    assert result.model_version == manifest.model_version
    assert result.preprocessing_id == "test-id"


def test_result_label_follows_decision_rule(manifest):
    assert build_analysis_result(0.25, manifest, "x").prediction_label is PredictionLabel.ECZEMA_CLASS_INDICATED
    assert build_analysis_result(0.75, manifest, "x").prediction_label is PredictionLabel.NOT_INDICATED


@pytest.mark.parametrize("raw", [0.25, 0.75])
def test_result_text_makes_no_clinical_or_accuracy_claims(manifest, raw):
    result = build_analysis_result(raw, manifest, "x")
    text = " ".join([result.disclaimer, result.observations, *result.suggested_general_guidance]).lower()
    assert "not a clinical or medical diagnosis" in result.disclaimer.lower()
    assert "not a diagnosis" in text or "does not rule out" in text
    for forbidden in ("accuracy", "%", "severity", "confidence", "detected eczema", "you have"):
        assert forbidden not in text
    assert result.disclaimer == EXPERIMENTAL_DISCLAIMER


def test_result_mentions_label_scope(manifest):
    observations = build_analysis_result(0.25, manifest, "x").observations
    assert "atopic dermatitis" in observations
    assert "healthy skin" in observations


def test_result_serialises_for_mongodb(manifest):
    dumped = build_analysis_result(0.25, manifest, "x").model_dump()
    assert dumped["prediction_label"] == "eczema_class_indicated"
    assert dumped["overall_severity"] is None
    assert dumped["confidence_score"] is None
    assert AIAnalysisResult(**dumped).prediction_label is PredictionLabel.ECZEMA_CLASS_INDICATED


# ---------------------------------------------------------------------------
# Service construction safety
# ---------------------------------------------------------------------------


def test_from_gate_refuses_denied_decision():
    decision = GateDecision(allowed=False, reasons=["validation pending"])
    with pytest.raises(ModelGateError) as excinfo:
        KerasInferenceService.from_gate(decision)
    assert "validation pending" in excinfo.value.reasons


def test_constructor_requires_preprocessing(manifest, tmp_path):
    with pytest.raises(ModelGateError):
        KerasInferenceService(tmp_path / "model.keras", manifest, None)


@pytest.mark.skipif(HAS_KERAS, reason="Only meaningful when Keras is not installed")
def test_constructor_without_keras_raises_clear_error(manifest, tmp_path):
    config = PreprocessingConfig.from_dict(
        {
            "target_height": 224,
            "target_width": 224,
            "resize_backend": "pillow",
            "interpolation": "nearest",
            "crop_mode": "stretch",
            "scaling": "raw_0_255",
            "apply_exif_transpose": False,
        }
    )
    with pytest.raises(MissingDependencyError):
        KerasInferenceService(tmp_path / "model.keras", manifest, config)
