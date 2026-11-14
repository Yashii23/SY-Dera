import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_create_assessment_with_mock_inference(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    files = {"file": ("scan1.jpg", sample_image_bytes, "image/jpeg")}
    data = {
        "body_site": "Forearm Crease",
        "symptoms": "Itching, Dryness, Redness",
        "triggers": "Weather, Stress",
        "notes": "Felt dryness after windy weather.",
    }
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data=data,
    )
    assert response.status_code == 201
    res = response.json()

    assert res["body_site"] == "Forearm Crease"
    assert res["symptoms"] == ["Itching", "Dryness", "Redness"]
    assert res["triggers"] == ["Weather", "Stress"]
    assert res["notes"] == "Felt dryness after windy weather."

    # Validate AI Mock output properties and disclaimers
    ai_result = res["ai_result"]
    assert ai_result["is_mock"] is True
    assert "MOCK RESULT" in ai_result["disclaimer"]
    assert "NOT A CLINICAL OR MEDICAL DIAGNOSIS" in ai_result["disclaimer"]
    assert ai_result["overall_severity"] == "moderate"  # 3 symptoms -> moderate
    assert len(ai_result["indicators"]) >= 5
    assert len(ai_result["suggested_general_guidance"]) > 0


@pytest.mark.asyncio
async def test_assessment_severity_variations(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    # Test Severe threshold (>= 4 symptoms)
    files = {"file": ("scan_severe.jpg", sample_image_bytes, "image/jpeg")}
    data = {"symptoms": "Itching, Dryness, Redness, Irritation, Burning"}
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data=data,
    )
    assert response.status_code == 201
    assert response.json()["ai_result"]["overall_severity"] == "severe"

    # Test Mild threshold (< 2 symptoms)
    files2 = {"file": ("scan_mild.jpg", sample_image_bytes, "image/jpeg")}
    data2 = {"symptoms": "Dryness"}
    response2 = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files2,
        data=data2,
    )
    assert response2.status_code == 201
    assert response2.json()["ai_result"]["overall_severity"] == "mild"


@pytest.mark.asyncio
async def test_list_assessments_history(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    # Seed 2 assessments
    for site in ["Wrist", "Elbow"]:
        files = {"file": (f"{site}.jpg", sample_image_bytes, "image/jpeg")}
        await async_client.post(
            "/api/v1/assessments/analyze",
            headers=auth_headers,
            files=files,
            data={"body_site": site, "symptoms": "Itching, Dryness"},
        )

    # Fetch history list
    response = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 2
    assert len(data["items"]) >= 2
    # Verify newest first ordering
    assert data["items"][0]["body_site"] == "Elbow"


@pytest.mark.asyncio
async def test_filter_assessments_by_severity(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    # Fetch filtered by mild
    response = await async_client.get(
        "/api/v1/assessments?severity=mild",
        headers=auth_headers,
    )
    assert response.status_code == 200
    for item in response.json()["items"]:
        assert item["severity"] == "mild"


@pytest.mark.asyncio
async def test_get_assessment_by_id(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    # Create one
    files = {"file": ("detail_test.jpg", sample_image_bytes, "image/jpeg")}
    created = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data={"body_site": "Neck"},
    )
    assessment_id = created.json()["id"]

    # Fetch it
    response = await async_client.get(
        f"/api/v1/assessments/{assessment_id}",
        headers=auth_headers,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == assessment_id
    assert data["body_site"] == "Neck"


@pytest.mark.asyncio
async def test_delete_assessment(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    # Create one
    files = {"file": ("to_delete.jpg", sample_image_bytes, "image/jpeg")}
    created = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files=files,
        data={"body_site": "Ankle"},
    )
    assessment_id = created.json()["id"]

    # Delete it
    del_res = await async_client.delete(
        f"/api/v1/assessments/{assessment_id}",
        headers=auth_headers,
    )
    assert del_res.status_code == 200

    # Ensure it's gone
    get_res = await async_client.get(
        f"/api/v1/assessments/{assessment_id}",
        headers=auth_headers,
    )
    assert get_res.status_code == 404
