import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_upload_valid_jpeg(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    files = {"file": ("skin_scan.jpg", sample_image_bytes, "image/jpeg")}
    data = {
        "body_site": "Forearm",
        "symptoms": "Itching, Dryness",
        "triggers": "Soap / Detergent",
    }
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data=data,
    )
    assert response.status_code == 201
    res = response.json()
    assert res["image_filename"].endswith(".jpg")
    assert res["image_url"].startswith("/uploads/")
    assert res["body_site"] == "Forearm"


@pytest.mark.asyncio
async def test_upload_valid_png(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_png_bytes: bytes,
):
    files = {"file": ("skin_scan.png", sample_png_bytes, "image/png")}
    data = {"body_site": "Hand"}
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data=data,
    )
    assert response.status_code == 201
    assert response.json()["image_filename"].endswith(".png")


@pytest.mark.asyncio
async def test_reject_fake_image_file(
    async_client: AsyncClient,
    auth_headers: dict,
):
    """Ensure disguised files (text content with image MIME) are rejected by Pillow verification."""
    fake_bytes = b"This is a plaintext script pretending to be a JPG"
    files = {"file": ("malicious.jpg", fake_bytes, "image/jpeg")}
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data={"body_site": "Forearm"},
    )
    assert response.status_code == 400
    assert "invalid or corrupted image" in response.json()["detail"].lower()


@pytest.mark.asyncio
async def test_reject_unsupported_mime(
    async_client: AsyncClient,
    auth_headers: dict,
):
    files = {"file": ("doc.pdf", b"%PDF-1.4 dummy", "application/pdf")}
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data={"body_site": "Forearm"},
    )
    assert response.status_code == 400
    assert "Allowed formats are JPEG, PNG, and WebP" in response.json()["detail"]


@pytest.mark.asyncio
async def test_reject_empty_file(
    async_client: AsyncClient,
    auth_headers: dict,
):
    files = {"file": ("empty.jpg", b"", "image/jpeg")}
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data={"body_site": "Forearm"},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
