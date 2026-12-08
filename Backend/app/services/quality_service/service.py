"""
Image-quality check service (EXPERIMENTAL). Completely separate from the eczema model.

Order of checks for an already-validated upload:
  1. Deterministic rule: if the shorter image side is below IMAGE_QUALITY_MIN_SIDE_PX,
     the image is REJECTED as low resolution (file property; no model involved).
  2. Quality CNN (models/image_quality_cnn.keras): ACCEPTABLE iff P(acceptable) >= the
     threshold recorded in the quality manifest (chosen on the validation split).
     When rejected, the reason is the most probable poor-quality class.

The model file is verified against the manifest SHA-256 before loading.
TensorFlow/Keras/NumPy are imported lazily.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas.image_quality import ImageQualityResult, QualityIssue, QualityStatus
from app.services.model_service.model_gate import sha256_file
from app.services.quality_service.preprocessing import QualityImageError, decode_rgb, image_to_array, resize_for_quality_model

logger = logging.getLogger("sy_dera.image_quality")

ISSUE_LABELS = {
    QualityIssue.BLURRY: "Blurry image",
    QualityIssue.UNDEREXPOSED: "Image too dark",
    QualityIssue.OVEREXPOSED: "Overexposed image",
    QualityIssue.POOR_LIGHTING: "Poor lighting",
    QualityIssue.LOW_RESOLUTION: "Low resolution",
    QualityIssue.OBSTRUCTED: "Skin area obstructed",
}
GUIDANCE = {
    QualityIssue.BLURRY: "Please hold your phone steady and retake the photo.",
    QualityIssue.UNDEREXPOSED: "Please capture the image in better lighting.",
    QualityIssue.POOR_LIGHTING: "Please capture the image in better lighting.",
    QualityIssue.OVEREXPOSED: "Avoid direct flash or excessive brightness.",
    QualityIssue.LOW_RESOLUTION: "Please upload a higher-resolution image.",
    QualityIssue.OBSTRUCTED: "Make sure the skin area is clearly visible.",
}
ACCEPTED_MESSAGE = "Image quality looks good. You can continue with your skin assessment."
REJECTED_MESSAGE = "Image quality is insufficient. Please upload another image."


class QualityModelUnavailable(RuntimeError):
    """The quality model cannot be used (missing dependency, file, manifest or integrity check)."""


def _rejected(issue: QualityIssue, method: str, width: int, height: int, **extra) -> ImageQualityResult:
    return ImageQualityResult(
        status=QualityStatus.REJECTED, acceptable=False, issue=issue, issue_label=ISSUE_LABELS[issue],
        message=REJECTED_MESSAGE, guidance=GUIDANCE[issue], method=method,
        image_width=width, image_height=height, **extra,
    )


class ImageQualityService:
    def __init__(self, model_path: Path, manifest_path: Path):
        self.model_path = Path(model_path)
        self.manifest = self._load_manifest(Path(manifest_path))
        if not self.model_path.is_file():
            raise QualityModelUnavailable(f"Quality model file not found at '{self.model_path}'.")
        if sha256_file(self.model_path) != self.manifest["model_sha256"]:
            raise QualityModelUnavailable("Quality model SHA-256 does not match its manifest.")
        try:
            import keras  # noqa: WPS433
            import numpy as np  # noqa: WPS433
        except ImportError as exc:
            raise QualityModelUnavailable(
                "TensorFlow/Keras are not installed. Run the backend from the ML environment (venv-ml)."
            ) from exc
        self._np = np
        try:
            self._model = keras.saving.load_model(str(self.model_path), compile=False)
        except Exception as exc:
            raise QualityModelUnavailable(f"Quality model could not be loaded ({type(exc).__name__}).") from exc
        if tuple(self._model.input_shape) != (None, 224, 224, 3) or tuple(self._model.output_shape) != (None, len(self.classes)):
            raise QualityModelUnavailable("Quality model shape does not match its manifest.")
        self._lock = threading.Lock()
        logger.warning("Experimental image-quality model loaded (%s).", self.manifest["model_name"])

    @staticmethod
    def _load_manifest(path: Path) -> Dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise QualityModelUnavailable(f"Quality model manifest not found at '{path}'.") from exc
        except Exception as exc:
            raise QualityModelUnavailable(f"Quality model manifest is invalid: {exc}") from exc
        required = ("model_name", "model_version", "model_sha256", "classes", "decision_threshold")
        missing = [k for k in required if k not in data]
        if missing:
            raise QualityModelUnavailable(f"Quality model manifest is missing keys: {missing}")
        if data["classes"][0] != "acceptable":
            raise QualityModelUnavailable("Quality model manifest must list 'acceptable' as class 0.")
        return data

    @property
    def classes(self) -> List[str]:
        return list(self.manifest["classes"])

    @property
    def threshold(self) -> float:
        return float(self.manifest["decision_threshold"])

    def check_sync(self, image_bytes: bytes) -> ImageQualityResult:
        image = decode_rgb(image_bytes)
        width, height = image.size
        if min(width, height) < settings.IMAGE_QUALITY_MIN_SIDE_PX:
            return _rejected(QualityIssue.LOW_RESOLUTION, "rule", width, height)

        batch = image_to_array(resize_for_quality_model(image))[None, ...]
        with self._lock:
            probs = self._np.asarray(self._model(batch, training=False), dtype=self._np.float64)[0]
        if probs.shape != (len(self.classes),) or not self._np.all(self._np.isfinite(probs)):
            raise QualityModelUnavailable("Quality model returned an invalid output.")
        probabilities = {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
        common = dict(
            model_name=self.manifest["model_name"], model_version=self.manifest["model_version"],
            decision_threshold=self.threshold, model_class_probabilities=probabilities,
        )
        if probs[0] >= self.threshold:
            return ImageQualityResult(
                status=QualityStatus.ACCEPTABLE, acceptable=True, message=ACCEPTED_MESSAGE,
                method="cnn", image_width=width, image_height=height, **common,
            )
        reason_idx = int(self._np.argmax(probs[1:])) + 1
        return _rejected(QualityIssue(self.classes[reason_idx]), "cnn", width, height, **common)


_lock = threading.Lock()
_service: Optional[ImageQualityService] = None


def get_quality_service() -> ImageQualityService:
    """Load (once) and return the quality service. Raises QualityModelUnavailable."""
    global _service
    with _lock:
        if _service is None:
            _service = ImageQualityService(
                Path(settings.IMAGE_QUALITY_MODEL_PATH), Path(settings.IMAGE_QUALITY_MANIFEST_PATH)
            )
        return _service


def reset_quality_service() -> None:
    global _service
    with _lock:
        _service = None


def check_resolution_rule(image_bytes: bytes) -> Optional[ImageQualityResult]:
    """Deterministic low-resolution rule (works without the model). None if the rule passes."""
    image = decode_rgb(image_bytes)
    width, height = image.size
    if min(width, height) < settings.IMAGE_QUALITY_MIN_SIDE_PX:
        return _rejected(QualityIssue.LOW_RESOLUTION, "rule", width, height)
    return None


async def check_image_quality(image_bytes: bytes) -> ImageQualityResult:
    """
    Full check used by the API. The resolution rule runs first and needs no model;
    otherwise the CNN is required (QualityModelUnavailable if it cannot be used).
    Raises QualityImageError for undecodable images.
    """
    rule = check_resolution_rule(image_bytes)
    if rule is not None:
        return rule
    service = await asyncio.to_thread(get_quality_service)
    return await asyncio.to_thread(service.check_sync, image_bytes)


def model_file_present() -> bool:
    return Path(settings.IMAGE_QUALITY_MODEL_PATH).is_file() and Path(settings.IMAGE_QUALITY_MANIFEST_PATH).is_file()


__all__ = [
    "ImageQualityService", "QualityModelUnavailable", "QualityImageError", "check_image_quality",
    "get_quality_service", "reset_quality_service", "model_file_present", "GUIDANCE", "ISSUE_LABELS",
    "ACCEPTED_MESSAGE",
]
