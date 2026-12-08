from typing import List, Union
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env file."""

    APP_NAME: str = "SY-Dera API"
    APP_ENV: str = "development"
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEBUG: bool = True

    # MongoDB Settings (Local Community Server by default, Atlas compatible)
    MONGODB_URL: str = "mongodb://localhost:27017"
    DATABASE_NAME: str = "sy_dera_db"

    # Authentication Settings
    JWT_SECRET_KEY: str = "sy-dera-dev-insecure-secret-key-change-in-production-12345"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440  # 24 hours

    # AI Model Strategy: "mock" (default) or "production"
    AI_SERVICE_TYPE: str = "mock"

    # Trained model artefacts (used only when AI_SERVICE_TYPE=production).
    # Paths are relative to the Backend working directory unless absolute.
    # Production inference is refused unless the manifest declares a validated
    # preprocessing configuration AND the validation report accepts it.
    MODEL_DIR: str = "models"
    MODEL_MANIFEST_PATH: str = "models/model_manifest.json"
    MODEL_VALIDATION_REPORT_PATH: str = "validation/validation_report.json"

    # DEVELOPMENT-ONLY experimental model preview (POST /api/v1/experimental/model-preview).
    # Disabled by default. It is always refused when APP_ENV is production or
    # AI_SERVICE_TYPE is production, and it never creates assessment records.
    # It does NOT use or affect the production model gate.
    EXPERIMENTAL_MODEL_PREVIEW_ENABLED: bool = True
    EXPERIMENTAL_MODEL_PATH: str = "../Model/models/weighted_mobilenetv2_best.keras"

    # EXPERIMENTAL image-quality check (separate CNN, see Backend/ml/image_quality).
    # When enabled, uploads to /assessments/analyze and the experimental preview are
    # quality-checked first; REJECTED images are not saved and never reach the eczema model.
    # Requires the ML environment (venv-ml). If the model is unavailable while enabled,
    # requests fail safely with HTTP 503 and nothing is saved.
    IMAGE_QUALITY_CHECK_ENABLED: bool = False
    IMAGE_QUALITY_MODEL_PATH: str = "models/image_quality_cnn.keras"
    IMAGE_QUALITY_MANIFEST_PATH: str = "models/image_quality_manifest.json"
    IMAGE_QUALITY_MIN_SIDE_PX: int = 224

    # File uploads
    UPLOAD_DIR: str = "uploads"
    MAX_IMAGE_SIZE_MB: int = 10

    # CORS
    ALLOWED_ORIGINS: Union[str, List[str]] = [
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Union[str, List[str]]) -> List[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
