from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from bson import ObjectId
from fastapi import HTTPException, UploadFile, status

from app.database import get_database
from app.schemas.diary import DiaryCreate, DiaryUpdate
from app.services.image_service import (
    delete_image_file,
    get_upload_path,
    validate_and_save_image,
)


async def create_diary_entry(
    user_id: str,
    payload: DiaryCreate,
    image_file: Optional[UploadFile] = None,
) -> Dict[str, Any]:
    """
    Create a new diary entry in MongoDB associated with the authenticated user.
    Optionally validates and attaches a skin image.
    """
    db = get_database()
    now = datetime.now(timezone.utc)

    saved_filename: Optional[str] = None
    if image_file is not None and getattr(image_file, "filename", None):
        saved_filename, _ = await validate_and_save_image(image_file)

    doc: Dict[str, Any] = {
        "user_id": user_id,
        "symptom_start_date": payload.symptom_start_date.isoformat(),
        "affected_area": payload.affected_area.strip(),
        "symptoms": payload.symptoms,
        "possible_triggers": payload.possible_triggers,
        "notes": payload.notes.strip() if payload.notes else None,
        "image_filename": saved_filename,
        "image_url": None,
        "created_at": now,
        "updated_at": now,
    }

    result = await db.diary_entries.insert_one(doc)
    doc_id = str(result.inserted_id)
    doc["id"] = doc_id

    if saved_filename:
        image_url = f"/api/v1/diary/{doc_id}/image"
        await db.diary_entries.update_one(
            {"_id": result.inserted_id},
            {"$set": {"image_url": image_url}},
        )
        doc["image_url"] = image_url

    return doc


async def get_user_diary_entries(
    user_id: str,
    page: int = 1,
    page_size: int = 20,
) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Retrieve all diary entries for the authenticated user, sorted newest first.
    Enforces user ownership.
    """
    db = get_database()
    query = {"user_id": user_id}

    total = await db.diary_entries.count_documents(query)
    skip = (page - 1) * page_size

    cursor = (
        db.diary_entries.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(page_size)
    )

    items: List[Dict[str, Any]] = []
    async for item in cursor:
        item["id"] = str(item["_id"])
        items.append(item)

    return total, items


async def get_diary_entry_by_id(diary_id: str, user_id: str) -> Dict[str, Any]:
    """
    Retrieve a single diary entry by ID, strictly enforcing user ownership.
    """
    if not ObjectId.is_valid(diary_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid diary entry identifier.",
        )

    db = get_database()
    doc = await db.diary_entries.find_one(
        {"_id": ObjectId(diary_id), "user_id": user_id}
    )

    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Diary entry not found.",
        )

    doc["id"] = str(doc["_id"])
    return doc


async def update_diary_entry(
    diary_id: str,
    user_id: str,
    payload: DiaryUpdate,
) -> Dict[str, Any]:
    """
    Update an existing diary entry. Only the owner can update it.
    """
    entry = await get_diary_entry_by_id(diary_id, user_id)
    db = get_database()
    now = datetime.now(timezone.utc)

    update_fields: Dict[str, Any] = {"updated_at": now}

    if payload.symptom_start_date is not None:
        update_fields["symptom_start_date"] = payload.symptom_start_date.isoformat()
    if payload.affected_area is not None:
        update_fields["affected_area"] = payload.affected_area.strip()
    if payload.symptoms is not None:
        update_fields["symptoms"] = payload.symptoms
    if payload.possible_triggers is not None:
        update_fields["possible_triggers"] = payload.possible_triggers
    if payload.notes is not None:
        update_fields["notes"] = payload.notes.strip() if payload.notes else None

    if payload.remove_image:
        if entry.get("image_filename"):
            delete_image_file(entry["image_filename"])
        update_fields["image_filename"] = None
        update_fields["image_url"] = None

    await db.diary_entries.update_one(
        {"_id": ObjectId(diary_id), "user_id": user_id},
        {"$set": update_fields},
    )

    updated_doc = await db.diary_entries.find_one(
        {"_id": ObjectId(diary_id), "user_id": user_id}
    )
    if not updated_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Diary entry not found after update.",
        )

    updated_doc["id"] = str(updated_doc["_id"])
    return updated_doc


async def delete_diary_entry(diary_id: str, user_id: str) -> bool:
    """
    Delete a diary entry and its associated stored image, enforcing ownership.
    """
    entry = await get_diary_entry_by_id(diary_id, user_id)
    db = get_database()

    if entry.get("image_filename"):
        delete_image_file(entry["image_filename"])

    await db.diary_entries.delete_one(
        {"_id": ObjectId(diary_id), "user_id": user_id}
    )
    return True


async def attach_image_to_diary(
    diary_id: str,
    user_id: str,
    file: UploadFile,
) -> Dict[str, Any]:
    """
    Upload and attach a validated skin image to an existing diary entry.
    Removes any previously attached image file.
    """
    entry = await get_diary_entry_by_id(diary_id, user_id)

    # Validate and save image via ImageService
    safe_filename, _ = await validate_and_save_image(file)

    # Clean up previous image file if present
    if entry.get("image_filename"):
        delete_image_file(entry["image_filename"])

    db = get_database()
    now = datetime.now(timezone.utc)
    image_url = f"/api/v1/diary/{diary_id}/image"

    await db.diary_entries.update_one(
        {"_id": ObjectId(diary_id), "user_id": user_id},
        {"$set": {
            "image_filename": safe_filename,
            "image_url": image_url,
            "updated_at": now,
        }},
    )

    updated = await db.diary_entries.find_one(
        {"_id": ObjectId(diary_id), "user_id": user_id}
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Diary entry not found.",
        )

    updated["id"] = str(updated["_id"])
    return updated


async def delete_diary_image(diary_id: str, user_id: str) -> Dict[str, Any]:
    """
    Detach and delete the image attached to a diary entry.
    """
    entry = await get_diary_entry_by_id(diary_id, user_id)

    if entry.get("image_filename"):
        delete_image_file(entry["image_filename"])

    db = get_database()
    now = datetime.now(timezone.utc)

    await db.diary_entries.update_one(
        {"_id": ObjectId(diary_id), "user_id": user_id},
        {"$set": {
            "image_filename": None,
            "image_url": None,
            "updated_at": now,
        }},
    )

    updated = await db.diary_entries.find_one(
        {"_id": ObjectId(diary_id), "user_id": user_id}
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Diary entry not found.",
        )

    updated["id"] = str(updated["_id"])
    return updated


async def get_diary_image_path(diary_id: str, user_id: str) -> Path:
    """
    Get the absolute disk path of a diary entry's image file.
    Ensures ownership and verifies the file exists on disk.
    """
    entry = await get_diary_entry_by_id(diary_id, user_id)

    if not entry.get("image_filename"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No image attached to this diary entry.",
        )

    file_path = get_upload_path() / entry["image_filename"]
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attached image file not found on server.",
        )

    return file_path
