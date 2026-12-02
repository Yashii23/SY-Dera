from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class SeverityLevel(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class IndicatorScore(BaseModel):
    """Specific observation indicator (e.g., redness, dryness)."""

    name: str = Field(..., description="Indicator name (e.g., Redness, Dryness & scaling)")
    description: str = Field(..., description="Brief explanation of the observation")
    score_percentage: int = Field(..., ge=0, le=100, description="Observed indicator intensity (0-100%)")
    level_label: str = Field(..., description="Descriptive label (e.g., Mild, Moderate, High)")


class AIAnalysisResult(BaseModel):
    """Output from the AI inference service (Mock or real)."""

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
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence level (0.0 to 1.0)",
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


class AssessmentListResponse(BaseModel):
    """Paginated list of assessment records."""

    total: int = Field(..., description="Total count of matching records")
    page: int = Field(default=1, description="Current page number")
    page_size: int = Field(default=20, description="Items per page")
    items: List[AssessmentSummaryItem] = Field(default_factory=list)
