"""
DEVELOPMENT-ONLY experimental model preview routes.

* Disabled by default (EXPERIMENTAL_MODEL_PREVIEW_ENABLED=false) -> 404.
* Always refused in production (APP_ENV or AI_SERVICE_TYPE = production) -> 403.
* Requires authentication. Never saves files or assessment records.
* Independent of the production model gate; POST /assessments/analyze is unaffected.
"""
import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import settings
from app.schemas.experimental import ExperimentalPreviewResponse, ExperimentalPreviewStatus
from app.routes.image_quality import enforce_image_quality
from app.services.image_service import validate_image_upload
from app.services.model_service.experimental_preview import (
    EXPERIMENTAL_WARNING,
    ExperimentalPreviewUnavailable,
    preview_status,
    production_block_reason,
    run_preview,
)
from app.services.model_service.keras_service import InvalidModelOutputError
from app.services.model_service.model_gate import ModelGateError, ModelManifestError
from app.services.model_service.preprocessing import MissingDependencyError, PreprocessingError
from app.utils.dependencies import get_current_user

logger = logging.getLogger("sy_dera.routes.experimental")

router = APIRouter(prefix="/api/v1/experimental", tags=["Experimental (development only)"])


def require_experimental_enabled() -> None:
    """Hide the endpoint unless explicitly enabled; refuse it in production."""
    if not settings.EXPERIMENTAL_MODEL_PREVIEW_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    reason = production_block_reason()
    if reason:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"The experimental model preview is not available in production ({reason}).",
        )


@router.get(
    "/status",
    response_model=ExperimentalPreviewStatus,
    summary="Experimental model preview availability",
    description="Reports whether the development-only experimental preview is enabled. Loads nothing.",
)
async def experimental_status() -> Dict[str, Any]:
    return preview_status()


@router.post(
    "/model-preview",
    response_model=ExperimentalPreviewResponse,
    dependencies=[Depends(require_experimental_enabled)],
    include_in_schema=settings.EXPERIMENTAL_MODEL_PREVIEW_ENABLED,
    summary="[EXPERIMENTAL - DEV ONLY] Raw MobileNetV2 output for an image",
    description=(
        f"**{EXPERIMENTAL_WARNING}**\n\n"
        "Runs the weighted MobileNetV2 model with the current *candidate* preprocessing and returns "
        "the raw sigmoid output (P(non_eczema)) and the provisional training-class indication from "
        "the provisional threshold. No severity, confidence or clinical indicators are produced. "
        "Nothing is saved. Enabled only when EXPERIMENTAL_MODEL_PREVIEW_ENABLED=true and never in production."
    ),
)
async def experimental_model_preview(
    file: UploadFile = File(..., description="Skin photo (JPEG, PNG, or WebP)"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    image_bytes = await validate_image_upload(file)

    # Experimental quality gate (when enabled): REJECTED images never reach the eczema model.
    await enforce_image_quality(image_bytes)

    try:
        return await run_preview(image_bytes)
    except MissingDependencyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Experimental preview unavailable: TensorFlow/Keras are not installed in this "
                "environment. Run the backend from the ML environment (venv-ml)."
            ),
        )
    except (ExperimentalPreviewUnavailable, ModelManifestError, ModelGateError) as exc:
        logger.error("Experimental preview unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Experimental preview unavailable: {exc}",
        )
    except PreprocessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The image could not be processed: {exc}",
        )
    except InvalidModelOutputError as exc:
        logger.error("Experimental preview produced an invalid output: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The model returned an invalid output. No result is shown.",
        )
