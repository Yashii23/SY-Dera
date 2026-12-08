"""
Tests for the production gate.

All artefacts are written to a temporary directory. The "model file" used here is
placeholder bytes for hash checks only; no model is loaded and no prediction is made.
The preprocessing dictionary below is an arbitrary syntactically valid value used to
exercise gate logic; it is NOT a selected or recommended configuration.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from app.services.model_service.model_gate import (
    ModelGateError,
    ModelManifestError,
    evaluate_production_gate,
    load_manifest,
    require_production_gate,
    sha256_file,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_MANIFEST = BACKEND_DIR / "models" / "model_manifest.json"
TEAM_MODEL = BACKEND_DIR.parent / "Model" / "models" / "weighted_mobilenetv2_best.keras"

PLACEHOLDER_BYTES = b"placeholder bytes - not a model"
PLACEHOLDER_SHA = hashlib.sha256(PLACEHOLDER_BYTES).hexdigest()

GATE_TEST_PREPROCESSING = {
    "target_height": 224,
    "target_width": 224,
    "resize_backend": "pillow",
    "interpolation": "nearest",
    "crop_mode": "stretch",
    "scaling": "raw_0_255",
    "apply_exif_transpose": False,
}


def _manifest(preprocessing=None, **overrides):
    data = {
        "manifest_version": 1,
        "model_name": "test_model",
        "model_version": "test",
        "model_file": "model.keras",
        "model_sha256": PLACEHOLDER_SHA,
        "input_shape": [224, 224, 3],
        "output": {"type": "sigmoid", "semantics": "sigmoid P(non_eczema)"},
        "decision_rule": {
            "eczema_class_indicated_when": "raw_output < threshold",
            "threshold": 0.6,
            "threshold_status": "candidate",
        },
        "preprocessing": preprocessing,
    }
    data.update(overrides)
    return data


def _report(preprocessing, status="accepted", sha=PLACEHOLDER_SHA, version=1):
    return {
        "report_version": version,
        "status": status,
        "model_sha256": sha,
        "selected_preprocessing": preprocessing,
    }


@pytest.fixture
def artefacts(tmp_path):
    """Write a complete, consistent set of artefacts and return a helper to mutate them."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "model.keras").write_bytes(PLACEHOLDER_BYTES)
    manifest_path = model_dir / "model_manifest.json"
    report_path = tmp_path / "validation_report.json"

    def write(manifest=None, report=None):
        if manifest is not None:
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        if report is not None:
            report_path.write_text(json.dumps(report), encoding="utf-8")
        return manifest_path, report_path, model_dir

    write(_manifest(copy.deepcopy(GATE_TEST_PREPROCESSING)), _report(copy.deepcopy(GATE_TEST_PREPROCESSING)))
    return write


def _evaluate(paths):
    manifest_path, report_path, model_dir = paths
    return evaluate_production_gate(manifest_path, report_path, model_dir)


# ---------------------------------------------------------------------------
# Repository state: production must currently be denied
# ---------------------------------------------------------------------------


def test_repository_manifest_is_well_formed_and_unvalidated():
    manifest = load_manifest(REPO_MANIFEST)
    assert manifest.preprocessing is None
    assert manifest.input_shape == (224, 224, 3)
    assert manifest.output_semantics == "sigmoid P(non_eczema)"
    assert manifest.decision_rule == "raw_output < threshold"
    assert manifest.threshold == 0.6
    assert manifest.threshold_status == "candidate"
    assert manifest.raw["output"]["class_index"] == {"0": "eczema", "1": "non_eczema"}


def test_repository_gate_denies_production(tmp_path):
    decision = evaluate_production_gate(
        REPO_MANIFEST, tmp_path / "missing_report.json", BACKEND_DIR / "models"
    )
    assert decision.allowed is False
    assert any("Preprocessing is not configured" in r for r in decision.reasons)
    assert any("Validation report not found" in r for r in decision.reasons)
    assert decision.preprocessing is None
    with pytest.raises(ModelGateError):
        require_production_gate(REPO_MANIFEST, tmp_path / "missing_report.json", BACKEND_DIR / "models")


@pytest.mark.skipif(not TEAM_MODEL.is_file(), reason="Teammate model file not present locally")
def test_repository_manifest_hash_matches_team_model_file():
    assert sha256_file(TEAM_MODEL) == load_manifest(REPO_MANIFEST).model_sha256


# ---------------------------------------------------------------------------
# Gate logic
# ---------------------------------------------------------------------------


def test_gate_allows_only_when_everything_is_consistent(artefacts):
    decision = _evaluate(artefacts())
    assert decision.allowed is True, decision.reasons
    assert decision.reasons == []
    assert decision.preprocessing.to_dict() == GATE_TEST_PREPROCESSING
    assert decision.model_path.name == "model.keras"


def test_unconfigured_preprocessing_is_denied(artefacts):
    decision = _evaluate(artefacts(manifest=_manifest(None)))
    assert not decision.allowed
    assert any("not configured" in r for r in decision.reasons)


def test_invalid_preprocessing_is_denied(artefacts):
    bad = dict(GATE_TEST_PREPROCESSING, scaling="guess")
    decision = _evaluate(artefacts(manifest=_manifest(bad), report=_report(bad)))
    assert not decision.allowed
    assert any("invalid" in r.lower() for r in decision.reasons)


def test_preprocessing_size_must_match_model_input(artefacts):
    other = dict(GATE_TEST_PREPROCESSING, target_height=192, target_width=192)
    decision = _evaluate(artefacts(manifest=_manifest(other), report=_report(other)))
    assert not decision.allowed
    assert any("does not match model input shape" in r for r in decision.reasons)


def test_missing_model_file_is_denied(artefacts):
    paths = artefacts()
    (paths[2] / "model.keras").unlink()
    decision = _evaluate(paths)
    assert not decision.allowed
    assert any("Model file not found" in r for r in decision.reasons)


def test_model_hash_mismatch_is_denied(artefacts):
    paths = artefacts()
    (paths[2] / "model.keras").write_bytes(b"different bytes")
    decision = _evaluate(paths)
    assert not decision.allowed
    assert any("SHA-256 mismatch" in r for r in decision.reasons)


def test_missing_report_is_denied(artefacts):
    paths = artefacts()
    paths[1].unlink()
    decision = _evaluate(paths)
    assert not decision.allowed
    assert any("Validation report not found" in r for r in decision.reasons)


def test_invalid_report_json_is_denied(artefacts):
    paths = artefacts()
    paths[1].write_text("{not json", encoding="utf-8")
    decision = _evaluate(paths)
    assert not decision.allowed
    assert any("not valid JSON" in r for r in decision.reasons)


@pytest.mark.parametrize("status", ["rejected", "inconclusive", None, "ACCEPTED"])
def test_report_status_must_be_accepted(artefacts, status):
    decision = _evaluate(artefacts(report=_report(GATE_TEST_PREPROCESSING, status=status)))
    assert not decision.allowed
    assert any("status" in r for r in decision.reasons)


def test_report_for_different_model_is_denied(artefacts):
    decision = _evaluate(artefacts(report=_report(GATE_TEST_PREPROCESSING, sha="0" * 64)))
    assert not decision.allowed
    assert any("different model" in r for r in decision.reasons)


def test_report_preprocessing_must_match_manifest(artefacts):
    other = dict(GATE_TEST_PREPROCESSING, interpolation="bilinear")
    decision = _evaluate(artefacts(report=_report(other)))
    assert not decision.allowed
    assert any("does not match the manifest" in r for r in decision.reasons)


def test_report_version_must_be_supported(artefacts):
    decision = _evaluate(artefacts(report=_report(GATE_TEST_PREPROCESSING, version=2)))
    assert not decision.allowed
    assert any("report_version" in r for r in decision.reasons)


def test_all_failure_reasons_are_reported(artefacts):
    paths = artefacts(manifest=_manifest(None))
    (paths[2] / "model.keras").write_bytes(b"different bytes")
    paths[1].unlink()
    decision = _evaluate(paths)
    assert not decision.allowed
    assert len(decision.reasons) >= 3


def test_require_gate_raises_with_reasons(artefacts):
    paths = artefacts(manifest=_manifest(None))
    with pytest.raises(ModelGateError) as excinfo:
        require_production_gate(*paths)
    assert excinfo.value.reasons
    assert "not available" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------


def test_missing_manifest_is_denied(tmp_path):
    decision = evaluate_production_gate(tmp_path / "nope.json", tmp_path / "r.json", tmp_path)
    assert not decision.allowed
    assert any("Model manifest not found" in r for r in decision.reasons)


@pytest.mark.parametrize(
    "overrides",
    [
        {"manifest_version": 2},
        {"input_shape": [224, 224]},
        {"input_shape": [224, 224, 1]},
        {"model_sha256": "abc"},
        {"output": {"type": "sigmoid"}},
        {"preprocessing": "mobilenet_v2"},
        {"decision_rule": {"eczema_class_indicated_when": "raw_output > threshold", "threshold": 0.6}},
        {"decision_rule": {"eczema_class_indicated_when": "raw_output < threshold", "threshold": 1.0}},
        {"decision_rule": {"eczema_class_indicated_when": "raw_output < threshold", "threshold": True}},
    ],
)
def test_malformed_manifest_is_rejected(tmp_path, overrides):
    data = _manifest(None)
    data.update(overrides)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelManifestError):
        load_manifest(path)


def test_manifest_missing_keys_is_rejected(tmp_path):
    data = _manifest(None)
    del data["preprocessing"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelManifestError):
        load_manifest(path)
