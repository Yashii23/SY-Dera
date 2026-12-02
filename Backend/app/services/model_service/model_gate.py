"""
Production gate for real model inference.

Production inference is permitted ONLY when every check below passes:

1. The model manifest exists and is well formed.
2. The manifest declares an explicit, valid preprocessing configuration
   (it is `null` until empirical validation has been completed).
3. The model file named in the manifest exists and its SHA-256 matches the manifest.
4. A validation report exists with `status == "accepted"`, refers to the same model
   SHA-256, and selected exactly the preprocessing configuration declared in the manifest.

If any check fails, the gate denies production and reports every failure reason.
There is no silent fallback to the mock service.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from app.services.model_service.preprocessing import (
    InvalidPreprocessingConfigError,
    PreprocessingConfig,
    PreprocessingNotConfiguredError,
)

PathLike = Union[str, Path]

SUPPORTED_MANIFEST_VERSION = 1
SUPPORTED_REPORT_VERSION = 1
SUPPORTED_DECISION_RULE = "raw_output < threshold"
ACCEPTED_REPORT_STATUS = "accepted"

_REQUIRED_MANIFEST_KEYS = (
    "manifest_version",
    "model_name",
    "model_version",
    "model_file",
    "model_sha256",
    "input_shape",
    "output",
    "decision_rule",
    "preprocessing",
)


class ModelGateError(RuntimeError):
    """Raised when production inference is requested but the gate denies it."""

    def __init__(self, reasons: List[str]):
        self.reasons = list(reasons)
        super().__init__(
            "Production AI inference is not available: " + "; ".join(self.reasons)
        )


class ModelManifestError(ValueError):
    """Raised when the model manifest is missing or malformed."""


@dataclass(frozen=True)
class ModelManifest:
    model_name: str
    model_version: str
    model_file: str
    model_sha256: str
    input_shape: Tuple[int, int, int]
    output_semantics: str
    decision_rule: str
    threshold: float
    threshold_status: str
    preprocessing: Optional[Dict[str, Any]]
    raw: Dict[str, Any] = field(repr=False, compare=False)


@dataclass
class GateDecision:
    allowed: bool
    reasons: List[str]
    manifest: Optional[ModelManifest] = None
    preprocessing: Optional[PreprocessingConfig] = None
    model_path: Optional[Path] = None

    def summary(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "model_name": self.manifest.model_name if self.manifest else None,
            "model_version": self.manifest.model_version if self.manifest else None,
            "preprocessing_id": self.preprocessing.id if self.preprocessing else None,
        }


def sha256_file(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, what: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ModelManifestError(f"{what} not found at '{path}'")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelManifestError(f"{what} at '{path}' is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelManifestError(f"{what} at '{path}' must contain a JSON object")
    return data


def load_manifest(path: PathLike) -> ModelManifest:
    """Load and structurally validate the model manifest."""
    data = _read_json(Path(path), "Model manifest")

    missing = [k for k in _REQUIRED_MANIFEST_KEYS if k not in data]
    if missing:
        raise ModelManifestError(f"Model manifest is missing keys: {missing}")
    if data["manifest_version"] != SUPPORTED_MANIFEST_VERSION:
        raise ModelManifestError(
            f"Unsupported manifest_version {data['manifest_version']!r}"
        )

    shape = data["input_shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)
        or shape[2] != 3
    ):
        raise ModelManifestError("input_shape must be [height, width, 3] with positive integers")

    output = data["output"]
    if not isinstance(output, dict) or not isinstance(output.get("semantics"), str):
        raise ModelManifestError("output.semantics must be a string")

    rule = data["decision_rule"]
    if not isinstance(rule, dict):
        raise ModelManifestError("decision_rule must be an object")
    threshold = rule.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < threshold < 1.0:
        raise ModelManifestError("decision_rule.threshold must be a number strictly between 0 and 1")
    if rule.get("eczema_class_indicated_when") != SUPPORTED_DECISION_RULE:
        raise ModelManifestError(
            f"Unsupported decision rule {rule.get('eczema_class_indicated_when')!r}; "
            f"expected '{SUPPORTED_DECISION_RULE}'"
        )

    sha = data["model_sha256"]
    if not isinstance(sha, str) or len(sha) != 64:
        raise ModelManifestError("model_sha256 must be a 64-character hex string")

    preprocessing = data["preprocessing"]
    if preprocessing is not None and not isinstance(preprocessing, dict):
        raise ModelManifestError("preprocessing must be null or an object")

    return ModelManifest(
        model_name=str(data["model_name"]),
        model_version=str(data["model_version"]),
        model_file=str(data["model_file"]),
        model_sha256=sha.lower(),
        input_shape=(shape[0], shape[1], shape[2]),
        output_semantics=output["semantics"],
        decision_rule=rule["eczema_class_indicated_when"],
        threshold=float(threshold),
        threshold_status=str(rule.get("threshold_status", "unspecified")),
        preprocessing=preprocessing,
        raw=data,
    )


def evaluate_production_gate(
    manifest_path: PathLike,
    report_path: PathLike,
    model_dir: PathLike,
) -> GateDecision:
    """Evaluate every gate condition and return a decision with all failure reasons."""
    reasons: List[str] = []

    # 1. Manifest
    try:
        manifest = load_manifest(manifest_path)
    except ModelManifestError as exc:
        return GateDecision(allowed=False, reasons=[str(exc)])

    # 2. Preprocessing declared and valid
    preprocessing: Optional[PreprocessingConfig] = None
    try:
        preprocessing = PreprocessingConfig.from_dict(manifest.preprocessing)
        if (preprocessing.target_height, preprocessing.target_width) != manifest.input_shape[:2]:
            reasons.append(
                "Preprocessing target size "
                f"{preprocessing.target_height}x{preprocessing.target_width} does not match "
                f"model input shape {manifest.input_shape[0]}x{manifest.input_shape[1]}"
            )
    except PreprocessingNotConfiguredError:
        reasons.append("Preprocessing is not configured in the model manifest (validation pending)")
    except InvalidPreprocessingConfigError as exc:
        reasons.append(f"Preprocessing configuration in manifest is invalid: {exc}")

    # 3. Model file present and matching hash
    model_path = Path(model_dir) / manifest.model_file
    if not model_path.is_file():
        reasons.append(f"Model file not found at '{model_path}'")
    else:
        actual_sha = sha256_file(model_path)
        if actual_sha != manifest.model_sha256:
            reasons.append(
                f"Model file SHA-256 mismatch (manifest {manifest.model_sha256[:12]}..., "
                f"file {actual_sha[:12]}...)"
            )

    # 4. Validation report accepted for this model and preprocessing
    try:
        report = _read_json(Path(report_path), "Validation report")
    except ModelManifestError as exc:
        reasons.append(str(exc))
    else:
        if report.get("report_version") != SUPPORTED_REPORT_VERSION:
            reasons.append(f"Unsupported validation report_version {report.get('report_version')!r}")
        status = report.get("status")
        if status != ACCEPTED_REPORT_STATUS:
            reasons.append(f"Validation report status is {status!r}, not '{ACCEPTED_REPORT_STATUS}'")
        report_sha = str(report.get("model_sha256", "")).lower()
        if report_sha != manifest.model_sha256:
            reasons.append("Validation report refers to a different model SHA-256")
        if report.get("selected_preprocessing") != manifest.preprocessing:
            reasons.append(
                "Validation report selected_preprocessing does not match the manifest preprocessing"
            )

    allowed = not reasons
    return GateDecision(
        allowed=allowed,
        reasons=reasons,
        manifest=manifest,
        preprocessing=preprocessing if allowed else None,
        model_path=model_path if allowed else None,
    )


def require_production_gate(
    manifest_path: PathLike,
    report_path: PathLike,
    model_dir: PathLike,
) -> GateDecision:
    """Return the gate decision if allowed, otherwise raise ModelGateError."""
    decision = evaluate_production_gate(manifest_path, report_path, model_dir)
    if not decision.allowed:
        raise ModelGateError(decision.reasons)
    return decision
