from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from bson import ObjectId
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from app.database import get_database
from app.schemas.assessment import (
    AssessmentListResponse,
    AssessmentResponse,
    AssessmentSummaryItem,
    SeverityLevel,
)
from app.routes.image_quality import enforce_image_quality
from app.services.image_service import delete_image_file, save_validated_image, validate_image_upload
from app.services.model_service.base import BaseInferenceService
from app.services.model_service.factory import get_inference_service
from app.utils.dependencies import get_current_user

router = APIRouter(prefix="/api/v1/assessments", tags=["Assessments & AI Analysis"])


def _parse_list_field(field_val: Optional[str]) -> List[str]:
    """Parse list inputs from form-data (supports JSON array or comma-separated string)."""
    if not field_val:
        return []
    field_val = field_val.strip()
    if not field_val:
        return []
    if field_val.startswith("[") and field_val.endswith("]"):
        try:
            parsed = json.loads(field_val)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
    # Fallback to comma-separated
    return [item.strip() for item in field_val.split(",") if item.strip()]


@router.post(
    "/analyze",
    response_model=AssessmentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload skin image and run AI assessment",
    description=(
        "Upload a validated skin photo alongside symptoms and triggers. "
        "Runs the replaceable AI inference service (defaulting to Mock during development) "
        "and saves the assessment to user history."
    ),
)
async def analyze_and_create_assessment(
    file: UploadFile = File(..., description="Skin photo (JPEG, PNG, or WebP)"),
    body_site: str = Form(default="Forearm", description="Body area (e.g., Forearm, Hand, Neck)"),
    symptoms: Optional[str] = Form(
        default=None,
        description="Comma-separated or JSON list of symptoms (e.g. 'Itching, Dryness, Redness')",
    ),
    triggers: Optional[str] = Form(
        default=None,
        description="Comma-separated or JSON list of triggers (e.g. 'Soap / Detergent, Weather')",
    ),
    notes: Optional[str] = Form(
        default=None,
        description="Optional personal notes or symptom diary",
    ),
    current_user: Dict[str, Any] = Depends(get_current_user),
    model_service: BaseInferenceService = Depends(get_inference_service),
):
    # 1. Validate the image (nothing is written yet)
    image_bytes = await validate_image_upload(file)

    # 2. Optional experimental image-quality gate (IMAGE_QUALITY_CHECK_ENABLED).
    #    A REJECTED image raises HTTP 422 here: it is not saved, no assessment is created,
    #    and the inference service (mock or eczema model) is never called.
    quality_result = await enforce_image_quality(image_bytes)

    # 3. Save the accepted / unchecked image securely
    safe_filename = save_validated_image(image_bytes, file.content_type)

    parsed_symptoms = _parse_list_field(symptoms)
    parsed_triggers = _parse_list_field(triggers)

    # 2. Run AI Inference (Replaceable service)
    try:
        metadata = {
            "body_site": body_site,
            "symptoms": parsed_symptoms,
            "triggers": parsed_triggers,
            "notes": notes,
            "user_id": current_user["id"],
        }
        ai_result = await model_service.analyze_image(
            image_bytes=image_bytes,
            metadata=metadata,
        )
    except Exception as exc:
        # Clean up saved file if model execution fails
        delete_image_file(safe_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"AI inference processing failed: {str(exc)}",
        )

    # 3. Save assessment record in MongoDB
    db = get_database()
    now = datetime.now(timezone.utc)
    image_url = f"/uploads/{safe_filename}"

    assessment_doc = {
        "user_id": current_user["id"],
        "created_at": now,
        "body_site": body_site,
        "symptoms": parsed_symptoms,
        "triggers": parsed_triggers,
        "notes": notes,
        "image_filename": safe_filename,
        "image_url": image_url,
        "ai_result": ai_result.model_dump(),
    }
    if quality_result is not None:
        assessment_doc["image_quality"] = quality_result.model_dump(mode="json")

    result = await db.assessments.insert_one(assessment_doc)

    return AssessmentResponse(
        id=str(result.inserted_id),
        user_id=current_user["id"],
        created_at=now,
        body_site=body_site,
        symptoms=parsed_symptoms,
        triggers=parsed_triggers,
        notes=notes,
        image_filename=safe_filename,
        image_url=image_url,
        ai_result=ai_result,
        image_quality=quality_result,
    )


@router.get(
    "",
    response_model=AssessmentListResponse,
    summary="Get user assessment history",
    description="Retrieve timeline of saved skin assessments sorted newest first, with optional severity filter.",
)
async def list_assessments(
    severity: Optional[SeverityLevel] = Query(
        default=None,
        description="Filter by severity level (mild, moderate, severe)",
    ),
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    db = get_database()
    query: Dict[str, Any] = {"user_id": current_user["id"]}

    if severity:
        query["ai_result.overall_severity"] = severity.value

    total = await db.assessments.count_documents(query)
    skip = (page - 1) * page_size

    cursor = (
        db.assessments.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(page_size)
    )

    items: List[AssessmentSummaryItem] = []
    async for doc in cursor:
        ai_res = doc.get("ai_result", {})
        items.append(
            AssessmentSummaryItem(
                id=str(doc["_id"]),
                created_at=doc["created_at"],
                body_site=doc.get("body_site", "Unspecified"),
                severity=ai_res.get("overall_severity", SeverityLevel.MILD),
                symptoms=doc.get("symptoms", []),
                triggers=doc.get("triggers", []),
                image_url=doc.get("image_url", ""),
                is_mock=ai_res.get("is_mock", True),
                prediction_label=ai_res.get("prediction_label"),
            )
        )

    return AssessmentListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=items,
    )


@router.get(
    "/{assessment_id}",
    response_model=AssessmentResponse,
    summary="Get single assessment details",
    description="Retrieve the complete assessment report and AI observations by ID.",
)
async def get_assessment_by_id(
    assessment_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        obj_id = ObjectId(assessment_id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid assessment identifier.",
        )

    db = get_database()
    doc = await db.assessments.find_one({"_id": obj_id, "user_id": current_user["id"]})

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment record not found.",
        )

    return AssessmentResponse(
        id=str(doc["_id"]),
        user_id=doc["user_id"],
        created_at=doc["created_at"],
        body_site=doc.get("body_site", "Unspecified"),
        symptoms=doc.get("symptoms", []),
        triggers=doc.get("triggers", []),
        notes=doc.get("notes"),
        image_filename=doc.get("image_filename", ""),
        image_url=doc.get("image_url", ""),
        ai_result=doc.get("ai_result", {}),
        image_quality=doc.get("image_quality"),
    )


@router.delete(
    "/{assessment_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete an assessment record",
    description="Remove an assessment from user history and clean up stored image file.",
)
async def delete_assessment(
    assessment_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        obj_id = ObjectId(assessment_id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid assessment identifier.",
        )

    db = get_database()
    doc = await db.assessments.find_one({"_id": obj_id, "user_id": current_user["id"]})

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assessment record not found.",
        )

    # Remove file from disk
    if "image_filename" in doc:
        delete_image_file(doc["image_filename"])

    await db.assessments.delete_one({"_id": obj_id})
    return {"message": "Assessment record deleted successfully."}
