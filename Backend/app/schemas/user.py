from datetime import datetime
from typing import Any, Dict, Optional
from pydantic import BaseModel, EmailStr, Field


class UserRegister(BaseModel):
    """Registration request payload."""

    email: EmailStr = Field(..., description="User email address")
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Password (minimum 8 characters)",
    )
    full_name: Optional[str] = Field(
        default=None,
        max_length=100,
        description="User's display name or nickname",
    )
    skin_type: Optional[str] = Field(
        default=None,
        description="Optional initial skin type (e.g. Dry, Oily, Sensitive)",
    )


class UserLogin(BaseModel):
    """Login request payload."""

    email: EmailStr = Field(..., description="User email address")
    password: str = Field(..., description="User password")


class UserResponse(BaseModel):
    """Public user response model (never exposes password hash)."""

    id: str = Field(..., description="Unique user identifier")
    email: EmailStr = Field(..., description="User email address")
    full_name: Optional[str] = None
    created_at: Optional[datetime] = Field(default=None, description="Account creation timestamp")
    last_login: Optional[datetime] = Field(default=None, description="Last login timestamp")
    onboarding_completed: bool = Field(default=False, description="Whether onboarding is completed")
    profile: Optional[Dict[str, Any]] = Field(default=None, description="User profile metadata")
    preferences: Optional[Dict[str, Any]] = Field(default=None, description="User preferences (theme, language, notifications, reminders)")


class PreferencesUpdate(BaseModel):
    """User preferences update payload."""

    theme: Optional[str] = Field(default=None, description="Preferred theme: 'light' or 'dark'")
    language: Optional[str] = Field(default=None, description="Preferred language code (e.g. 'en')")
    notifications: Optional[bool] = Field(default=None, description="Enable or disable notifications")
    treatment_reminders: Optional[bool] = Field(default=None, description="Enable or disable reminders")
    onboarding_completed: Optional[bool] = Field(default=None, description="Whether onboarding is finished")
    extra: Optional[Dict[str, Any]] = Field(default=None, description="Additional preferences")


class ProfileUpdate(BaseModel):
    """User profile update payload."""

    full_name: Optional[str] = Field(default=None, max_length=100, description="Display name")
    skin_type: Optional[str] = Field(default=None, description="Skin type classification")
    onboarding_completed: Optional[bool] = Field(default=None, description="Onboarding status")
    profile: Optional[Dict[str, Any]] = Field(default=None, description="Metadata dictionary")


class Token(BaseModel):
    """JWT Bearer access token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: Optional[UserResponse] = Field(default=None, description="Authenticated user profile")


class TokenData(BaseModel):
    """Decoded token payload structure."""

    user_id: str
    email: Optional[str] = None
