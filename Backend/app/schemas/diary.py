from datetime import date, datetime
import json
from typing import Any, List, Optional
from pydantic import BaseModel, Field, field_validator


def _parse_list_field(v: Any) -> List[str]:
    """Helper to parse list fields from form-data (supports JSON array or comma-separated string)."""
    if v is None:
        return []
    if isinstance(v, list):
        return [str(item).strip() for item in v if str(item).strip()]
    if isinstance(v, str):
        cleaned = v.strip()
        if not cleaned:
            return []
        if cleaned.startswith("[") and cleaned.endswith("]"):
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            except Exception:
                pass
        return [item.strip() for item in cleaned.split(",") if item.strip()]
    return []


class DiaryBase(BaseModel):
    """Base schema for Personal Skin Diary entries."""

    symptom_start_date: date = Field(
        ...,
        description="Date when symptoms first started (YYYY-MM-DD)",
        json_schema_extra={"example": "2026-10-25"},
    )
    affected_area: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Affected body area (e.g., 'Right arm', 'Neck', 'Hands')",
        json_schema_extra={"example": "Right arm"},
    )
    symptoms: List[str] = Field(
        default_factory=list,
        description="List of experienced symptoms (e.g., Redness, Dryness, Itching)",
        json_schema_extra={"example": ["Redness", "Dryness", "Itching"]},
    )
    possible_triggers: List[str] = Field(
        default_factory=list,
        description="List of suspected triggers or exposures (e.g., Dust, Soap)",
        json_schema_extra={"example": ["Dust", "Soap"]},
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Personal notes, observations, or diary details",
        json_schema_extra={"example": "Itching increased at night"},
    )

    @field_validator("affected_area")
    @classmethod
    def validate_affected_area(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("affected_area cannot be empty or blank")
        return cleaned

    @field_validator("symptoms", "possible_triggers", mode="before")
    @classmethod
    def clean_string_list(cls, v: Any) -> List[str]:
        return _parse_list_field(v)


class DiaryCreate(DiaryBase):
    """Payload schema for creating a new skin diary entry."""

    pass


class DiaryUpdate(BaseModel):
    """Payload schema for updating an existing skin diary entry (all fields optional)."""

    symptom_start_date: Optional[date] = Field(
        default=None,
        description="Updated symptom start date (YYYY-MM-DD)",
        json_schema_extra={"example": "2026-10-25"},
    )
    affected_area: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Updated affected body area",
        json_schema_extra={"example": "Right forearm"},
    )
    symptoms: Optional[List[str]] = Field(
        default=None,
        description="Updated list of symptoms",
        json_schema_extra={"example": ["Redness", "Dryness"]},
    )
    possible_triggers: Optional[List[str]] = Field(
        default=None,
        description="Updated list of possible triggers",
        json_schema_extra={"example": ["Soap"]},
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Updated personal diary notes",
        json_schema_extra={"example": "Condition improved after applying moisturizer"},
    )
    remove_image: Optional[bool] = Field(
        default=False,
        description="Set to true if you wish to detach and delete the current image",
    )

    @field_validator("affected_area")
    @classmethod
    def validate_affected_area(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("affected_area cannot be empty or blank")
            return cleaned
        return v

    @field_validator("symptoms", "possible_triggers", mode="before")
    @classmethod
    def clean_string_list(cls, v: Any) -> Optional[List[str]]:
        if v is None:
            return None
        return _parse_list_field(v)


class DiaryResponse(BaseModel):
    """Public diary response model."""

    id: str = Field(..., description="Unique diary entry identifier")
    user_id: str = Field(..., description="Owner user ID")
    symptom_start_date: date = Field(..., description="Date symptoms began (YYYY-MM-DD)")
    affected_area: str = Field(..., description="Affected body area")
    symptoms: List[str] = Field(default_factory=list, description="List of symptoms")
    possible_triggers: List[str] = Field(default_factory=list, description="List of triggers")
    notes: Optional[str] = Field(default=None, description="Personal notes")
    image_filename: Optional[str] = Field(default=None, description="Stored image filename, if any")
    image_url: Optional[str] = Field(default=None, description="Relative URL to retrieve the stored scan image")
    created_at: datetime = Field(..., description="Timestamp of record creation")
    updated_at: datetime = Field(..., description="Timestamp of last update")


class DiaryListResponse(BaseModel):
    """Paginated list of diary entries."""

    total: int = Field(..., description="Total count of diary entries for user")
    page: int = Field(default=1, description="Current page number")
    page_size: int = Field(default=20, description="Items per page")
    items: List[DiaryResponse] = Field(default_factory=list, description="List of diary entries")
