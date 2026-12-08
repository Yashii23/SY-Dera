from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class QualityStatus(str, Enum):
    ACCEPTABLE = "ACCEPTABLE"
    REJECTED = "REJECTED"


class QualityIssue(str, Enum):
    BLURRY = "blurry"
    UNDEREXPOSED = "underexposed"
    OVEREXPOSED = "overexposed"
    POOR_LIGHTING = "poor_lighting"
    LOW_RESOLUTION = "low_resolution"
    OBSTRUCTED = "obstructed"


class ImageQualityResult(BaseModel):
    """Result of the experimental image-quality check (separate from the eczema model)."""

    model_config = ConfigDict(protected_namespaces=())

    status: QualityStatus
    acceptable: bool
    issue: Optional[QualityIssue] = Field(default=None, description="Detected problem when REJECTED")
    issue_label: Optional[str] = None
    message: str
    guidance: Optional[str] = Field(default=None, description="Retake guidance when REJECTED")
    method: str = Field(..., description="'rule' (deterministic resolution check) or 'cnn' (quality model)")
    image_width: int
    image_height: int
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    decision_threshold: Optional[float] = Field(
        default=None, description="Image is ACCEPTABLE when P(acceptable) >= this threshold"
    )
    model_class_probabilities: Optional[Dict[str, float]] = Field(
        default=None,
        description="Uncalibrated softmax outputs of the quality CNN (not quality scores). Null for rule decisions.",
    )
    experimental: bool = True
    disclaimer: str = (
        "Experimental image-quality check trained on synthetic degradations. "
        "Not clinically validated."
    )


class ImageQualityStatusResponse(BaseModel):
    enabled: bool
    model_file_present: bool
    experimental: bool = True
    min_side_px: int
