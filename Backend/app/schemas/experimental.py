from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ExperimentalPreviewStatus(BaseModel):
    enabled: bool = Field(..., description="Whether the development-only experimental preview is available")
    reason: Optional[str] = Field(default=None, description="Why the preview is unavailable, if disabled")
    warning: Optional[str] = None


class ExperimentalPreviewResponse(BaseModel):
    """
    Development-only experimental model output. Not clinically validated, not a
    diagnosis, and never saved as an assessment.
    """

    model_config = ConfigDict(protected_namespaces=())

    experimental: Literal[True] = True
    clinically_validated: Literal[False] = False
    saved: Literal[False] = Field(False, description="Experimental results are never stored")
    warning: str
    model_name: str
    model_version: str
    model_sha256: str
    raw_output: float = Field(..., ge=0.0, le=1.0, description="Unmodified sigmoid output of the model")
    raw_output_semantics: str = Field(..., description="Meaning of raw_output, e.g. 'sigmoid P(non_eczema)'")
    decision_rule: str
    provisional_threshold: float
    threshold_status: str
    provisional_training_class_indication: Literal[
        "eczema_training_class_indicated",
        "eczema_training_class_not_indicated",
    ]
    preprocessing_id: str
    preprocessing: Dict[str, Any]
    preprocessing_status: str
    limitations: List[str]
