"""
Backward-compatibility tests for assessment records and the AI result schema.

These tests cover the preparatory change that makes `overall_severity` optional,
so that inference services which do not produce a severity grading can store
results without breaking assessment history.

The records seeded here are schema fixtures written directly into the in-memory
test database. They are NOT model predictions and contain no probability or
classification output.
"""
from datetime import datetime, timedelta, timezone

import pytest
from httpx import AsyncClient

from app.config import settings
from app.main import app
from app.schemas.assessment import AIAnalysisResult, AssessmentSummaryItem
from app.services.model_service.factory import get_inference_service
from app.services.model_service.mock_service import MockInferenceService


def _ai_result_without_severity() -> dict:
    """An ai_result sub-document whose overall_severity is explicitly null."""
    return {
        "is_mock": True,
        "disclaimer": "Schema compatibility fixture. Not a model output.",
        "overall_severity": None,
        "confidence_score": 0.0,
        "indicators": [],
        "observations": "Schema compatibility fixture without a severity grading.",
        "suggested_general_guidance": [],
    }


def _legacy_ai_result_missing_severity_key() -> dict:
    """An older-style ai_result sub-document with no overall_severity key at all."""
    result = _ai_result_without_severity()
    del result["overall_severity"]
    return result


async def _seed_assessment(db, user_id: str, body_site: str, ai_result: dict, minutes_ago: int = 0):
    doc = {
        "user_id": user_id,
        "created_at": datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
        "body_site": body_site,
        "symptoms": [],
        "triggers": [],
        "notes": None,
        "image_filename": "fixture.jpg",
        "image_url": "/uploads/fixture.jpg",
        "ai_result": ai_result,
    }
    result = await db.assessments.insert_one(doc)
    return str(result.inserted_id)


# ---------------------------------------------------------------------------
# Test isolation: inference service is pinned to the mock
# ---------------------------------------------------------------------------


def test_inference_dependency_is_pinned_to_mock():
    override = app.dependency_overrides.get(get_inference_service)
    assert override is not None
    assert isinstance(override(), MockInferenceService)
    assert settings.AI_SERVICE_TYPE == "mock"


@pytest.mark.asyncio
async def test_analyze_uses_mock_even_if_env_requests_production(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
    monkeypatch,
):
    """A production setting in .env must not leak into the test suite."""
    monkeypatch.setattr(settings, "AI_SERVICE_TYPE", "production")
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"body_site": "Hand", "symptoms": "Itching"},
    )
    assert response.status_code == 201
    assert response.json()["ai_result"]["is_mock"] is True


# ---------------------------------------------------------------------------
# Schema compatibility
# ---------------------------------------------------------------------------


def test_ai_result_schema_accepts_missing_severity():
    result = AIAnalysisResult(**_legacy_ai_result_missing_severity_key())
    assert result.overall_severity is None
    assert result.model_dump()["overall_severity"] is None


def test_ai_result_schema_accepts_null_severity():
    result = AIAnalysisResult(**_ai_result_without_severity())
    assert result.overall_severity is None


def test_ai_result_schema_still_accepts_existing_severity_values():
    for value in ("mild", "moderate", "severe"):
        payload = _ai_result_without_severity()
        payload["overall_severity"] = value
        assert AIAnalysisResult(**payload).overall_severity.value == value


def test_ai_result_schema_rejects_unknown_severity():
    payload = _ai_result_without_severity()
    payload["overall_severity"] = "critical"
    with pytest.raises(Exception):
        AIAnalysisResult(**payload)


def test_summary_item_accepts_null_severity():
    item = AssessmentSummaryItem(
        id="abc",
        created_at=datetime.now(timezone.utc),
        body_site="Hand",
        severity=None,
        symptoms=[],
        triggers=[],
        image_url="/uploads/x.jpg",
        is_mock=True,
    )
    assert item.severity is None


# ---------------------------------------------------------------------------
# Assessment history with records lacking severity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_lists_record_with_null_severity(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
):
    await _seed_assessment(mock_mongodb, test_user["id"], "Wrist", _ai_result_without_severity())

    response = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["items"][0]["body_site"] == "Wrist"
    assert data["items"][0]["severity"] is None


@pytest.mark.asyncio
async def test_history_preserves_legacy_default_when_severity_key_missing(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
):
    """Existing behaviour: records without the key at all are still reported as 'mild'."""
    await _seed_assessment(
        mock_mongodb, test_user["id"], "Elbow", _legacy_ai_result_missing_severity_key()
    )

    response = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["items"][0]["severity"] == "mild"


@pytest.mark.asyncio
async def test_history_mixes_mock_and_null_severity_records(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
    sample_image_bytes: bytes,
):
    # A record created through the API with the mock service (2 symptoms -> moderate)
    created = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"body_site": "Neck", "symptoms": "Itching, Dryness"},
    )
    assert created.status_code == 201

    # An older record without severity
    await _seed_assessment(
        mock_mongodb, test_user["id"], "Ankle", _ai_result_without_severity(), minutes_ago=60
    )

    response = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert response.status_code == 200
    items = response.json()["items"]
    assert [i["body_site"] for i in items] == ["Neck", "Ankle"]  # newest first
    assert items[0]["severity"] == "moderate"
    assert items[1]["severity"] is None


@pytest.mark.asyncio
async def test_severity_filter_excludes_records_without_severity(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
    sample_image_bytes: bytes,
):
    await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"body_site": "Hand", "symptoms": "Dryness"},  # 1 symptom -> mild
    )
    await _seed_assessment(mock_mongodb, test_user["id"], "Wrist", _ai_result_without_severity())

    response = await async_client.get("/api/v1/assessments?severity=mild", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["items"][0]["body_site"] == "Hand"
    assert data["items"][0]["severity"] == "mild"


@pytest.mark.asyncio
async def test_get_and_delete_record_with_null_severity(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
):
    assessment_id = await _seed_assessment(
        mock_mongodb, test_user["id"], "Wrist", _ai_result_without_severity()
    )

    detail = await async_client.get(f"/api/v1/assessments/{assessment_id}", headers=auth_headers)
    assert detail.status_code == 200
    assert detail.json()["ai_result"]["overall_severity"] is None

    deleted = await async_client.delete(f"/api/v1/assessments/{assessment_id}", headers=auth_headers)
    assert deleted.status_code == 200

    gone = await async_client.get(f"/api/v1/assessments/{assessment_id}", headers=auth_headers)
    assert gone.status_code == 404


@pytest.mark.asyncio
async def test_null_severity_records_remain_user_isolated(
    async_client: AsyncClient,
    auth_headers: dict,
    other_auth_headers: dict,
    test_user: dict,
    mock_mongodb,
):
    assessment_id = await _seed_assessment(
        mock_mongodb, test_user["id"], "Wrist", _ai_result_without_severity()
    )

    other_list = await async_client.get("/api/v1/assessments", headers=other_auth_headers)
    assert other_list.status_code == 200
    assert other_list.json()["total"] == 0

    other_detail = await async_client.get(
        f"/api/v1/assessments/{assessment_id}", headers=other_auth_headers
    )
    assert other_detail.status_code == 404

    other_delete = await async_client.delete(
        f"/api/v1/assessments/{assessment_id}", headers=other_auth_headers
    )
    assert other_delete.status_code == 404


@pytest.mark.asyncio
async def test_history_requires_authentication(async_client: AsyncClient):
    response = await async_client.get("/api/v1/assessments")
    assert response.status_code in (401, 403)


# ---------------------------------------------------------------------------
# Phase 1: optional confidence and image-classifier fields
# ---------------------------------------------------------------------------


def test_ai_result_schema_accepts_missing_confidence():
    payload = _ai_result_without_severity()
    del payload["confidence_score"]
    result = AIAnalysisResult(**payload)
    assert result.confidence_score is None
    for field in (
        "prediction_label",
        "model_raw_output",
        "model_output_semantics",
        "decision_threshold",
        "model_name",
        "model_version",
        "preprocessing_id",
    ):
        assert getattr(result, field) is None


def test_ai_result_schema_rejects_unknown_prediction_label():
    payload = _ai_result_without_severity()
    payload["prediction_label"] = "eczema"
    with pytest.raises(Exception):
        AIAnalysisResult(**payload)


@pytest.mark.asyncio
async def test_mock_results_are_unchanged_and_carry_no_classifier_fields(
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
):
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"symptoms": "Itching, Dryness, Redness"},
    )
    assert response.status_code == 201
    ai = response.json()["ai_result"]
    assert ai["is_mock"] is True
    assert ai["overall_severity"] == "moderate"
    assert isinstance(ai["confidence_score"], float)
    assert len(ai["indicators"]) == 5
    assert ai["prediction_label"] is None
    assert ai["model_raw_output"] is None

    history = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert history.json()["items"][0]["prediction_label"] is None


@pytest.mark.asyncio
async def test_history_exposes_stored_prediction_label(
    async_client: AsyncClient,
    auth_headers: dict,
    test_user: dict,
    mock_mongodb,
):
    """Schema round-trip only: the label is a stored fixture value, not a model output."""
    ai_result = _ai_result_without_severity()
    del ai_result["confidence_score"]
    ai_result["is_mock"] = False
    ai_result["prediction_label"] = "not_indicated"
    assessment_id = await _seed_assessment(mock_mongodb, test_user["id"], "Wrist", ai_result)

    history = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert history.status_code == 200
    item = history.json()["items"][0]
    assert item["prediction_label"] == "not_indicated"
    assert item["severity"] is None
    assert item["is_mock"] is False

    detail = await async_client.get(f"/api/v1/assessments/{assessment_id}", headers=auth_headers)
    assert detail.status_code == 200
    assert detail.json()["ai_result"]["confidence_score"] is None
