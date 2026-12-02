"""
Production mode must fail safely while the model has not been validated.

These tests switch AI_SERVICE_TYPE to "production" (in-process only) against the
repository's real manifest, whose preprocessing is unconfigured, and verify that:
* the factory raises ModelGateError (no silent fallback to the mock),
* application startup is refused,
* the analyze endpoint returns 503 and saves neither an image nor a record,
* the health endpoint reports the model as unavailable with reasons,
* existing history keeps working.
"""
from pathlib import Path

import pytest
from httpx import AsyncClient

from app.config import settings
from app.main import app, lifespan
from app.services.model_service.factory import get_inference_service
from app.services.model_service.mock_service import MockInferenceService
from app.services.model_service.model_gate import ModelGateError

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def production_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "AI_SERVICE_TYPE", "production")
    monkeypatch.setattr(settings, "MODEL_DIR", str(BACKEND_DIR / "models"))
    monkeypatch.setattr(settings, "MODEL_MANIFEST_PATH", str(BACKEND_DIR / "models" / "model_manifest.json"))
    monkeypatch.setattr(settings, "MODEL_VALIDATION_REPORT_PATH", str(tmp_path / "validation_report.json"))
    app.dependency_overrides.pop(get_inference_service, None)
    get_inference_service.cache_clear()
    yield
    get_inference_service.cache_clear()


def _upload_files():
    return sorted(p.name for p in Path(settings.UPLOAD_DIR).glob("*") if p.is_file())


def test_factory_refuses_production_without_validation(production_mode):
    with pytest.raises(ModelGateError) as excinfo:
        get_inference_service()
    assert any("not configured" in r for r in excinfo.value.reasons)


def test_factory_mock_mode_still_returns_mock(monkeypatch):
    monkeypatch.setattr(settings, "AI_SERVICE_TYPE", "mock")
    get_inference_service.cache_clear()
    try:
        assert isinstance(get_inference_service(), MockInferenceService)
    finally:
        get_inference_service.cache_clear()


@pytest.mark.asyncio
async def test_startup_is_refused_in_production_mode(production_mode):
    with pytest.raises(ModelGateError):
        async with lifespan(app):
            pass


@pytest.mark.asyncio
async def test_analyze_returns_503_and_saves_nothing(
    production_mode,
    async_client: AsyncClient,
    auth_headers: dict,
    sample_image_bytes: bytes,
    mock_mongodb,
):
    uploads_before = _upload_files()
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"body_site": "Hand"},
    )
    assert response.status_code == 503
    assert "No assessment was saved" in response.json()["detail"]
    assert await mock_mongodb.assessments.count_documents({}) == 0
    assert _upload_files() == uploads_before


@pytest.mark.asyncio
async def test_analyze_still_requires_authentication_in_production(production_mode, async_client, sample_image_bytes):
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
    )
    assert response.status_code in (401, 403)


@pytest.mark.asyncio
async def test_health_reports_model_unavailable(production_mode, async_client: AsyncClient):
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    ai = response.json()["ai_service"]
    assert ai["type"] == "production"
    assert ai["is_mock"] is False
    assert ai["model"]["status"] == "unavailable"
    assert any("not configured" in r for r in ai["model"]["reasons"])


@pytest.mark.asyncio
async def test_health_in_mock_mode_does_not_touch_model(async_client: AsyncClient):
    response = await async_client.get("/api/v1/health")
    assert response.json()["ai_service"]["model"] == {"status": "not_in_use"}


@pytest.mark.asyncio
async def test_history_still_works_in_production_mode(
    production_mode, async_client: AsyncClient, auth_headers: dict
):
    response = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["total"] == 0
