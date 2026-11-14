from bson import ObjectId
import pytest
from httpx import AsyncClient

from app.database import get_database


@pytest.mark.asyncio
async def test_create_diary_entry_json_success(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
):
    """Test creating a diary entry using standard JSON payload."""
    payload = {
        "symptom_start_date": "2026-10-25",
        "affected_area": "Right arm",
        "symptoms": ["Redness", "Dryness", "Itching"],
        "possible_triggers": ["Dust", "Soap"],
        "notes": "Itching increased at night",
    }
    response = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json=payload,
    )
    assert response.status_code == 201
    data = response.json()

    assert "id" in data
    assert data["user_id"] == test_user["id"]
    assert data["symptom_start_date"] == "2026-10-25"
    assert data["affected_area"] == "Right arm"
    assert data["symptoms"] == ["Redness", "Dryness", "Itching"]
    assert data["possible_triggers"] == ["Dust", "Soap"]
    assert data["notes"] == "Itching increased at night"
    assert data["image_filename"] is None
    assert data["image_url"] is None
    assert "created_at" in data
    assert "updated_at" in data


@pytest.mark.asyncio
async def test_create_diary_entry_with_image_multipart(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    """Test creating a diary entry via multipart form-data with an attached skin image."""
    files = {"file": ("skin_patch.jpg", sample_image_bytes, "image/jpeg")}
    data = {
        "symptom_start_date": "2026-10-28",
        "affected_area": "Neck",
        "symptoms": "Redness, Swelling",
        "possible_triggers": "New Skincare Product",
        "notes": "Mild flareup after applying lotion",
    }
    response = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        data=data,
        files=files,
    )
    assert response.status_code == 201
    res = response.json()
    assert res["affected_area"] == "Neck"
    assert res["symptoms"] == ["Redness", "Swelling"]
    assert res["possible_triggers"] == ["New Skincare Product"]
    assert res["image_filename"] is not None
    assert res["image_filename"].endswith(".jpg")
    assert res["image_url"] == f"/api/v1/diary/{res['id']}/image"


@pytest.mark.asyncio
async def test_create_diary_missing_required_fields(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test validation errors when mandatory fields are omitted or blank."""
    # Missing affected_area
    res1 = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25"},
    )
    assert res1.status_code == 422

    # Missing symptom_start_date
    res2 = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"affected_area": "Left leg"},
    )
    assert res2.status_code == 422

    # Blank / whitespace-only affected_area
    res3 = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "   "},
    )
    assert res3.status_code == 422


@pytest.mark.asyncio
async def test_create_diary_invalid_date(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test validation rejection of malformed or invalid calendar dates."""
    res1 = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "not-a-date", "affected_area": "Forearm"},
    )
    assert res1.status_code == 422

    # Invalid calendar day
    res2 = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-02-31", "affected_area": "Forearm"},
    )
    assert res2.status_code == 422


@pytest.mark.asyncio
async def test_get_all_diary_entries_newest_first(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test retrieving all diary entries sorted by creation timestamp (newest first)."""
    # Create entry 1
    await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-20", "affected_area": "Wrist"},
    )
    # Create entry 2
    await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-22", "affected_area": "Elbow"},
    )

    response = await async_client.get("/api/v1/diary", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 2
    items = data["items"]
    assert len(items) >= 2
    # Verify newest first sorting
    assert items[0]["affected_area"] == "Elbow"
    assert items[1]["affected_area"] == "Wrist"


@pytest.mark.asyncio
async def test_get_single_diary_entry_success(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test retrieving a single diary entry by ID."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={
            "symptom_start_date": "2026-10-25",
            "affected_area": "Right Knee",
            "symptoms": ["Itching"],
        },
    )
    diary_id = created.json()["id"]

    response = await async_client.get(f"/api/v1/diary/{diary_id}", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == diary_id
    assert data["affected_area"] == "Right Knee"


@pytest.mark.asyncio
async def test_get_single_diary_entry_invalid_and_not_found(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test retrieving non-existent or malformed diary IDs."""
    # Malformed ID
    res1 = await async_client.get("/api/v1/diary/notanobjectid", headers=auth_headers)
    assert res1.status_code == 400
    assert "Invalid diary entry identifier" in res1.json()["detail"]

    # Non-existent ID
    res2 = await async_client.get(f"/api/v1/diary/{ObjectId()}", headers=auth_headers)
    assert res2.status_code == 404
    assert "not found" in res2.json()["detail"].lower()


@pytest.mark.asyncio
async def test_update_diary_entry(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test updating existing diary entry fields."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={
            "symptom_start_date": "2026-10-25",
            "affected_area": "Left Hand",
            "notes": "Initial notes",
        },
    )
    diary_id = created.json()["id"]

    update_payload = {
        "affected_area": "Left Hand (Knuckles)",
        "symptoms": ["Dryness", "Scaling"],
        "notes": "Updated: applied prescribed ointment",
    }
    response = await async_client.put(
        f"/api/v1/diary/{diary_id}",
        headers=auth_headers,
        json=update_payload,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["affected_area"] == "Left Hand (Knuckles)"
    assert data["symptoms"] == ["Dryness", "Scaling"]
    assert data["notes"] == "Updated: applied prescribed ointment"
    assert data["symptom_start_date"] == "2026-10-25"  # Unchanged
    assert data["updated_at"] >= data["created_at"]


@pytest.mark.asyncio
async def test_delete_diary_entry(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test deleting an existing diary entry."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "Chest"},
    )
    diary_id = created.json()["id"]

    del_res = await async_client.delete(f"/api/v1/diary/{diary_id}", headers=auth_headers)
    assert del_res.status_code == 200

    # Ensure it no longer exists
    get_res = await async_client.get(f"/api/v1/diary/{diary_id}", headers=auth_headers)
    assert get_res.status_code == 404


@pytest.mark.asyncio
async def test_unauthenticated_requests_rejected(
    async_client: AsyncClient,
):
    """Ensure all diary endpoints strictly reject unauthenticated requests."""
    valid_id = str(ObjectId())

    # POST
    r1 = await async_client.post("/api/v1/diary", json={"affected_area": "Arm"})
    assert r1.status_code in {401, 403}

    # GET all
    r2 = await async_client.get("/api/v1/diary")
    assert r2.status_code in {401, 403}

    # GET one
    r3 = await async_client.get(f"/api/v1/diary/{valid_id}")
    assert r3.status_code in {401, 403}

    # PUT
    r4 = await async_client.put(f"/api/v1/diary/{valid_id}", json={"affected_area": "Arm"})
    assert r4.status_code in {401, 403}

    # DELETE
    r5 = await async_client.delete(f"/api/v1/diary/{valid_id}")
    assert r5.status_code in {401, 403}


@pytest.mark.asyncio
async def test_prevent_cross_user_access(
    async_client: AsyncClient,
    auth_headers: dict,
    other_auth_headers: dict,
):
    """Ensure User A cannot view, modify, delete, or list User B's diary entries."""
    # User A creates a record
    create_res = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "User A Area"},
    )
    user_a_entry_id = create_res.json()["id"]

    # User B attempts to read User A's entry
    get_res = await async_client.get(
        f"/api/v1/diary/{user_a_entry_id}",
        headers=other_auth_headers,
    )
    assert get_res.status_code == 404

    # User B attempts to update User A's entry
    put_res = await async_client.put(
        f"/api/v1/diary/{user_a_entry_id}",
        headers=other_auth_headers,
        json={"affected_area": "Malicious Update"},
    )
    assert put_res.status_code == 404

    # User B attempts to delete User A's entry
    del_res = await async_client.delete(
        f"/api/v1/diary/{user_a_entry_id}",
        headers=other_auth_headers,
    )
    assert del_res.status_code == 404

    # User B listing diary entries should NOT see User A's record
    list_res = await async_client.get("/api/v1/diary", headers=other_auth_headers)
    assert list_res.status_code == 200
    user_b_ids = [item["id"] for item in list_res.json()["items"]]
    assert user_a_entry_id not in user_b_ids


@pytest.mark.asyncio
async def test_upload_and_delete_diary_image(
    async_client: AsyncClient,
    auth_headers: dict,
    other_auth_headers: dict,
    sample_png_bytes: bytes,
):
    """Test separate image attachment, secure download, and deletion on a diary entry."""
    # 1. Create entry without image
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "Right Forearm"},
    )
    diary_id = created.json()["id"]
    assert created.json()["image_filename"] is None

    # 2. Upload image to the entry
    files = {"file": ("skin_photo.png", sample_png_bytes, "image/png")}
    up_res = await async_client.post(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
        files=files,
    )
    assert up_res.status_code == 200
    assert up_res.json()["image_filename"].endswith(".png")
    assert up_res.json()["image_url"] == f"/api/v1/diary/{diary_id}/image"

    # 3. Stream image via authenticated endpoint
    get_img = await async_client.get(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
    )
    assert get_img.status_code == 200
    assert get_img.headers["content-type"] == "image/png"

    # 4. Another user CANNOT access this image (unauthorized access prevented)
    other_img = await async_client.get(
        f"/api/v1/diary/{diary_id}/image",
        headers=other_auth_headers,
    )
    assert other_img.status_code == 404

    # 5. Delete image
    del_img = await async_client.delete(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
    )
    assert del_img.status_code == 200
    assert del_img.json()["image_filename"] is None

    # 6. Verify image endpoint returns 404 now
    get_img_after = await async_client.get(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
    )
    assert get_img_after.status_code == 404


@pytest.mark.asyncio
async def test_reject_invalid_image_format_for_diary(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test rejecting unsupported MIME types (e.g. PDF)."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "Shoulder"},
    )
    diary_id = created.json()["id"]

    files = {"file": ("document.pdf", b"%PDF-1.4 sample", "application/pdf")}
    res = await async_client.post(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
        files=files,
    )
    assert res.status_code == 400
    assert "Allowed formats are JPEG, PNG, and WebP" in res.json()["detail"]


@pytest.mark.asyncio
async def test_reject_fake_corrupted_image_for_diary(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test rejecting disguised text scripts posing as images."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "Shoulder"},
    )
    diary_id = created.json()["id"]

    fake_bytes = b"echo 'Malicious shell script disguising as image'"
    files = {"file": ("exploit.jpg", fake_bytes, "image/jpeg")}
    res = await async_client.post(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
        files=files,
    )
    assert res.status_code == 400
    assert "corrupted" in res.json()["detail"].lower() or "invalid" in res.json()["detail"].lower()


@pytest.mark.asyncio
async def test_reject_oversized_image_for_diary(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Test rejecting images exceeding the 10MB limit."""
    created = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json={"symptom_start_date": "2026-10-25", "affected_area": "Shoulder"},
    )
    diary_id = created.json()["id"]

    oversized_bytes = b"0" * (11 * 1024 * 1024)  # 11MB
    files = {"file": ("huge.jpg", oversized_bytes, "image/jpeg")}
    res = await async_client.post(
        f"/api/v1/diary/{diary_id}/image",
        headers=auth_headers,
        files=files,
    )
    assert res.status_code == 413
    assert "exceeds maximum allowed size" in res.json()["detail"]


@pytest.mark.asyncio
async def test_mongodb_persistence(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
):
    """Directly query the MongoDB database collection to verify persistence and schema integrity."""
    payload = {
        "symptom_start_date": "2026-10-29",
        "affected_area": "Lower Back",
        "symptoms": ["Itching", "Texture Changes"],
        "possible_triggers": ["Sweating"],
        "notes": "Persisting directly to MongoDB verification",
    }
    create_res = await async_client.post(
        "/api/v1/diary",
        headers=auth_headers,
        json=payload,
    )
    assert create_res.status_code == 201
    diary_id = create_res.json()["id"]

    # Query MongoDB directly
    db = get_database()
    doc = await db.diary_entries.find_one({"_id": ObjectId(diary_id)})
    assert doc is not None
    assert doc["user_id"] == test_user["id"]
    assert doc["symptom_start_date"] == "2026-10-29"
    assert doc["affected_area"] == "Lower Back"
    assert doc["symptoms"] == ["Itching", "Texture Changes"]
    assert doc["possible_triggers"] == ["Sweating"]
    assert doc["notes"] == "Persisting directly to MongoDB verification"
    assert "created_at" in doc
    assert "updated_at" in doc

    # Test persistence of update
    await async_client.put(
        f"/api/v1/diary/{diary_id}",
        headers=auth_headers,
        json={"affected_area": "Lower Back (Left side)"},
    )
    updated_doc = await db.diary_entries.find_one({"_id": ObjectId(diary_id)})
    assert updated_doc["affected_area"] == "Lower Back (Left side)"
