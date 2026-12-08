"""
EXPERIMENTAL image-quality check routes (separate from the eczema model).

GET  /api/v1/image-quality/status  -> whether the check is enabled (no model loading)
POST /api/v1/image-quality/check   -> check one uploaded image; nothing is saved

Also provides `enforce_image_quality()` used by /assessments/analyze and the experimental
preview: when the feature is enabled, REJECTED images stop the request (HTTP 422) before
anything is saved and before any eczema/mock model is called.
"""
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import settings
from app.schemas.image_quality import ImageQualityResult, ImageQualityStatusResponse
from app.services.image_service import validate_image_upload
from app.services.quality_service.preprocessing import QualityImageError
from app.services.quality_service.service import (
    QualityModelUnavailable,
    check_image_quality,
    model_file_present,
)
from app.utils.dependencies import get_current_user

logger = logging.getLogger("sy_dera.routes.image_quality")

router = APIRouter(prefix="/api/v1/image-quality", tags=["Image Quality (experimental)"])

UNAVAILABLE_DETAIL = (
    "The image-quality check is enabled but its model is unavailable, so the image could not be "
    "checked. Nothing was saved. Please try again later."
)


async def run_quality_check(image_bytes: bytes) -> ImageQualityResult:
    """Run the check, translating failures into safe HTTP errors."""
    try:
        return await check_image_quality(image_bytes)
    except QualityImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"The image could not be read: {exc}")
    except QualityModelUnavailable as exc:
        logger.error("Image-quality model unavailable: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=UNAVAILABLE_DETAIL)


def quality_rejection_error(result: ImageQualityResult) -> HTTPException:
    return HTTPException(
        status_code=422,  # Unprocessable: the image is valid but its quality is insufficient
        detail={
            "code": "image_quality_rejected",
            "message": f"{result.issue_label}. {result.guidance}",
            "image_quality": result.model_dump(mode="json"),
        },
    )


async def enforce_image_quality(image_bytes: bytes) -> Optional[ImageQualityResult]:
    """
    If the feature is enabled: return the ACCEPTABLE result, or raise 422 for REJECTED images
    (503 if the model is unavailable). If disabled: return None and change nothing.
    """
    if not settings.IMAGE_QUALITY_CHECK_ENABLED:
        return None
    result = await run_quality_check(image_bytes)
    if not result.acceptable:
        raise quality_rejection_error(result)
    return result


def require_quality_enabled() -> None:
    if not settings.IMAGE_QUALITY_CHECK_ENABLED:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")


@router.get("/status", response_model=ImageQualityStatusResponse, summary="Image-quality check availability")
async def image_quality_status() -> Dict[str, Any]:
    return {
        "enabled": bool(settings.IMAGE_QUALITY_CHECK_ENABLED),
        "model_file_present": model_file_present(),
        "experimental": True,
        "min_side_px": settings.IMAGE_QUALITY_MIN_SIDE_PX,
    }


@router.post(
    "/check",
    response_model=ImageQualityResult,
    dependencies=[Depends(require_quality_enabled)],
    summary="[EXPERIMENTAL] Check whether a skin photo is good enough for assessment",
    description=(
        "Validates the upload and runs the experimental image-quality CNN (after a deterministic "
        "minimum-resolution rule). Returns ACCEPTABLE or REJECTED with the detected issue and retake "
        "guidance. Nothing is saved and the eczema model is not called. Not clinically validated."
    ),
)
async def check_image(
    file: UploadFile = File(..., description="Skin photo (JPEG, PNG, or WebP)"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    content = await validate_image_upload(file)
    return await run_quality_check(content)
