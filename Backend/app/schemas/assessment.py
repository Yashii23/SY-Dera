from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field

from app.schemas.image_quality import ImageQualityResult


class SeverityLevel(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class PredictionLabel(str, Enum):
    """
    Binary classifier decision for services that perform image classification.

    `eczema_class_indicated` means the classifier's output fell on the side of the
    decision threshold associated with its training "Eczema" class. It is not a
    diagnosis.
    """

    ECZEMA_CLASS_INDICATED = "eczema_class_indicated"
    NOT_INDICATED = "not_indicated"


class IndicatorScore(BaseModel):
    """Specific observation indicator (e.g., redness, dryness)."""

    name: str = Field(..., description="Indicator name (e.g., Redness, Dryness & scaling)")
    description: str = Field(..., description="Brief explanation of the observation")
    score_percentage: int = Field(..., ge=0, le=100, description="Observed indicator intensity (0-100%)")
    level_label: str = Field(..., description="Descriptive label (e.g., Mild, Moderate, High)")


class AIAnalysisResult(BaseModel):
    """Output from the AI inference service (Mock or real)."""

    # Allow field names such as `model_name` / `model_version` without pydantic warnings.
    model_config = ConfigDict(protected_namespaces=())

    is_mock: bool = Field(
        default=True,
        description="Flag indicating if this result is from a mock/development model",
    )
    disclaimer: str = Field(
        default="MOCK RESULT - FOR PROTOTYPE DEMONSTRATION ONLY. NOT A CLINICAL OR MEDICAL DIAGNOSIS.",
        description="Prominent safety and clinical disclaimer",
    )
    overall_severity: Optional[SeverityLevel] = Field(
        default=None,
        description=(
            "Assessed severity category (mild, moderate, severe). "
            "May be null when the inference service does not produce a severity grading."
        ),
    )
    confidence_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Model confidence level (0.0 to 1.0). "
            "Null when the inference service does not provide a calibrated confidence."
        ),
    )
    indicators: List[IndicatorScore] = Field(
        default_factory=list,
        description="Granular visual indicators assessed",
    )
    observations: str = Field(
        ...,
        description="High-level observations or notes",
    )
    suggested_general_guidance: List[str] = Field(
        default_factory=list,
        description="Standard non-medical comfort/skincare lifestyle suggestions",
    )

    # --- Optional image-classifier fields (null for the mock service and older records) ---
    prediction_label: Optional[PredictionLabel] = Field(
        default=None,
        description="Binary classifier decision, when produced by an image classification model",
    )
    model_raw_output: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Unmodified model output value. Its meaning is given by model_output_semantics",
    )
    model_output_semantics: Optional[str] = Field(
        default=None,
        description="What model_raw_output represents, e.g. 'sigmoid P(non_eczema)'",
    )
    decision_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Threshold applied to model_raw_output to obtain prediction_label",
    )
    model_name: Optional[str] = Field(default=None, description="Identifier of the model used")
    model_version: Optional[str] = Field(default=None, description="Version of the model used")
    preprocessing_id: Optional[str] = Field(
        default=None,
        description="Identifier of the image preprocessing configuration used",
    )


class AssessmentCreate(BaseModel):
    """Assessment submission metadata (sent with the uploaded skin image)."""

    body_site: Optional[str] = Field(
        default="Unspecified",
        description="Body location of the scan (e.g., Forearm, Hand, Neck)",
    )
    symptoms: List[str] = Field(
        default_factory=list,
        description="Selected symptoms (e.g., Itching, Dryness, Redness)",
    )
    triggers: List[str] = Field(
        default_factory=list,
        description="Selected possible triggers (e.g., Weather, Soap / Detergent)",
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional personal notes or symptoms diary",
    )


class AssessmentResponse(BaseModel):
    """Full assessment record response."""

    id: str = Field(..., description="Assessment unique ID")
    user_id: str = Field(..., description="Owner user ID")
    created_at: datetime = Field(..., description="Timestamp of scan creation")
    body_site: str
    symptoms: List[str]
    triggers: List[str]
    notes: Optional[str] = None
    image_filename: str = Field(..., description="Stored image filename")
    image_url: str = Field(..., description="Relative URL to retrieve the stored scan image")
    ai_result: AIAnalysisResult = Field(..., description="AI inference result details")
    image_quality: Optional[ImageQualityResult] = Field(
        default=None,
        description="Experimental image-quality check result (present only when the check was enabled)",
    )


class AssessmentSummaryItem(BaseModel):
    """Brief summary item for list/history view."""

    id: str
    created_at: datetime
    body_site: str
    severity: Optional[SeverityLevel] = Field(
        default=None,
        description="Severity category, or null when the assessment has no severity grading",
    )
    symptoms: List[str]
    triggers: List[str]
    image_url: str
    is_mock: bool
    prediction_label: Optional[PredictionLabel] = Field(
        default=None,
        description="Binary classifier decision, or null for mock and older records",
    )


class AssessmentListResponse(BaseModel):
    """Paginated list of assessment records."""

    total: int = Field(..., description="Total count of matching records")
    page: int = Field(default=1, description="Current page number")
    page_size: int = Field(default=20, description="Items per page")
    items: List[AssessmentSummaryItem] = Field(default_factory=list)
