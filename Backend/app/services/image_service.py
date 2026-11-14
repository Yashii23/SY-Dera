import io
import os
import uuid
from pathlib import Path
from typing import Tuple
from fastapi import HTTPException, UploadFile, status
from PIL import Image
from app.config import settings

ALLOWED_MIME_TYPES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

MAX_FILE_BYTES = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024


def get_upload_path() -> Path:
    """Return the absolute path to the uploads directory, ensuring it exists."""
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


async def validate_and_save_image(file: UploadFile) -> Tuple[str, bytes]:
    """
    Validate the uploaded file:
    1. MIME type validation against allowed image types.
    2. File size within allowed maximum limit.
    3. Image integrity & header inspection via Pillow (ensures real image bytes, not masked scripts).
    4. Secure unique filename generation and persistence.

    Returns:
        Tuple of (saved_filename, raw_image_bytes)
    """
    if not file.content_type or file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid file type '{file.content_type}'. "
                f"Allowed formats are JPEG, PNG, and WebP."
            ),
        )

    # Read bytes
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image file is empty.",
        )

    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
            detail=f"Image file exceeds maximum allowed size of {settings.MAX_IMAGE_SIZE_MB}MB.",
        )

    # Deep inspection with Pillow to verify image data integrity and format
    try:
        image_stream = io.BytesIO(content)
        with Image.open(image_stream) as img:
            img.verify()  # Verifies file header and integrity
            format_name = (img.format or "").upper()
            if format_name not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unrecognized or unsupported image format '{format_name}'.",
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File contains invalid or corrupted image data: {str(exc)}",
        )

    # Determine extension and generate a secure random filename
    ext = ALLOWED_MIME_TYPES.get(file.content_type.lower(), ".jpg")
    safe_filename = f"{uuid.uuid4().hex}{ext}"

    # Persist to disk
    upload_dir = get_upload_path()
    file_path = upload_dir / safe_filename
    with open(file_path, "wb") as f:
        f.write(content)

    return safe_filename, content


def delete_image_file(filename: str) -> None:
    """Safely delete an uploaded image file if an operation fails or assessment is deleted."""
    try:
        file_path = get_upload_path() / filename
        if file_path.exists() and file_path.is_file():
            os.remove(file_path)
    except Exception:
        pass
