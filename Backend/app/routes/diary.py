from typing import Any, Dict, Optional
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.schemas.diary import (
    DiaryCreate,
    DiaryListResponse,
    DiaryResponse,
    DiaryUpdate,
)
from app.services import diary_service
from app.utils.dependencies import get_current_user

router = APIRouter(prefix="/api/v1/diary", tags=["Personal Skin Diary"])


@router.post(
    "",
    response_model=DiaryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new personal skin diary entry",
    description=(
        "Create a personal skin diary record for tracking symptoms, affected areas, "
        "and suspected triggers. Accepts either application/json or multipart/form-data "
        "with an optional skin image."
    ),
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": DiaryCreate.model_json_schema()
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "symptom_start_date": {
                                "type": "string",
                                "format": "date",
                                "example": "2026-10-25",
                                "description": "Date symptoms started (YYYY-MM-DD)",
                            },
                            "affected_area": {
                                "type": "string",
                                "example": "Right arm",
                                "description": "Affected body area",
                            },
                            "symptoms": {
                                "type": "string",
                                "example": "Redness, Dryness, Itching",
                                "description": "Comma-separated or JSON list of symptoms",
                            },
                            "possible_triggers": {
                                "type": "string",
                                "example": "Dust, Soap",
                                "description": "Comma-separated or JSON list of triggers",
                            },
                            "notes": {
                                "type": "string",
                                "example": "Itching increased at night",
                                "description": "Personal notes",
                            },
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "Optional skin image file (JPEG, PNG, WebP up to 10MB)",
                            },
                        },
                        "required": ["symptom_start_date", "affected_area"],
                    }
                },
            },
        }
    },
)
async def create_diary_entry(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        start_date_raw = form.get("symptom_start_date")
        area_raw = form.get("affected_area")

        # Support single string, comma-separated, or multiple keys
        symptoms_list = form.getlist("symptoms")
        symptoms_raw = symptoms_list if len(symptoms_list) > 1 else form.get("symptoms")

        triggers_list = form.getlist("possible_triggers")
        triggers_raw = triggers_list if len(triggers_list) > 1 else form.get("possible_triggers")

        notes_raw = form.get("notes")
        file_obj = form.get("file")

        try:
            payload = DiaryCreate(
                symptom_start_date=start_date_raw,
                affected_area=area_raw,
                symptoms=symptoms_raw,
                possible_triggers=triggers_raw,
                notes=notes_raw,
            )
        except ValidationError as exc:
            raise RequestValidationError(exc.errors())

        upload_file = file_obj if hasattr(file_obj, "filename") and hasattr(file_obj, "read") and file_obj.filename else None
        return await diary_service.create_diary_entry(current_user["id"], payload, upload_file)
    else:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON payload.",
            )

        try:
            payload = DiaryCreate.model_validate(body)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors())

        return await diary_service.create_diary_entry(current_user["id"], payload, image_file=None)


@router.get(
    "",
    response_model=DiaryListResponse,
    summary="Get all diary entries for the current user",
    description="Retrieve all personal skin diary entries belonging to the authenticated user, sorted newest first.",
)
async def list_diary_entries(
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=20, ge=1, le=100, description="Items per page"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    total, items = await diary_service.get_user_diary_entries(
        user_id=current_user["id"],
        page=page,
        page_size=page_size,
    )
    return DiaryListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=items,
    )


@router.get(
    "/{diary_id}",
    response_model=DiaryResponse,
    summary="Get a specific diary entry",
    description="Retrieve a single diary entry by ID. Strictly verifies user ownership.",
)
async def get_diary_entry(
    diary_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return await diary_service.get_diary_entry_by_id(diary_id, current_user["id"])


@router.put(
    "/{diary_id}",
    response_model=DiaryResponse,
    summary="Update an existing diary entry",
    description="Update an existing diary entry. Only the owner can update it.",
)
async def update_diary_entry(
    diary_id: str,
    payload: DiaryUpdate,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return await diary_service.update_diary_entry(diary_id, current_user["id"], payload)


@router.delete(
    "/{diary_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a diary entry",
    description="Delete an existing diary entry and its attached image. Only the owner can delete it.",
)
async def delete_diary_entry(
    diary_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await diary_service.delete_diary_entry(diary_id, current_user["id"])
    return {"message": "Diary entry deleted successfully."}


@router.post(
    "/{diary_id}/image",
    response_model=DiaryResponse,
    summary="Upload or update image for a diary entry",
    description="Upload an image (JPEG, PNG, WebP) to associate with an existing diary entry.",
)
async def upload_diary_image(
    diary_id: str,
    file: UploadFile = File(..., description="Skin photo (JPEG, PNG, WebP up to 10MB)"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return await diary_service.attach_image_to_diary(diary_id, current_user["id"], file)


@router.delete(
    "/{diary_id}/image",
    response_model=DiaryResponse,
    summary="Remove image from a diary entry",
    description="Detach and delete the image associated with a diary entry.",
)
async def delete_diary_image(
    diary_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return await diary_service.delete_diary_image(diary_id, current_user["id"])


@router.get(
    "/{diary_id}/image",
    summary="Retrieve skin image for a diary entry",
    description="Stream the image file if owned by the authenticated user. Prevents unauthorized access.",
)
async def get_diary_image(
    diary_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    file_path = await diary_service.get_diary_image_path(diary_id, current_user["id"])
    ext = file_path.suffix.lower()
    media_type = "image/jpeg"
    if ext == ".png":
        media_type = "image/png"
    elif ext == ".webp":
        media_type = "image/webp"

    return FileResponse(path=str(file_path), media_type=media_type)
