"""
Tests for the DEVELOPMENT-ONLY experimental model preview endpoint.

Checks that it is disabled by default, refused in production, requires auth,
validates uploads, fails safely when the model or ML dependencies are missing,
never saves anything, and leaves the mock assessment flow and production gate intact.

The "real model" tests run only where Keras and the model file are available
(the Python 3.12 venv-ml environment). They run the actual model on an image and
only check structural properties of the output.
"""
import importlib.util
import io
from pathlib import Path

import pytest
from httpx import AsyncClient
from PIL import Image

from app.config import Settings, settings
from app.main import app
from app.services.model_service import experimental_preview
from app.services.model_service.factory import get_inference_service
from app.services.model_service.model_gate import ModelGateError

BACKEND_DIR = Path(__file__).resolve().parents[1]
REAL_MODEL = BACKEND_DIR.parent / "Model" / "models" / "weighted_mobilenetv2_best.keras"
MANIFEST = BACKEND_DIR / "models" / "model_manifest.json"
HAS_KERAS = importlib.util.find_spec("keras") is not None
SAMPLE_DATASET_IMAGE = next(
    iter(sorted((BACKEND_DIR.parent / "Model" / "dataset" / "processed" / "test").glob("*/*.jpg"))), None
)

ENDPOINT = "/api/v1/experimental/model-preview"
STATUS = "/api/v1/experimental/status"
FORBIDDEN_KEYS = {"overall_severity", "severity", "confidence", "confidence_score", "indicators", "redness", "dryness"}


def _jpeg(size=(320, 240), color=(190, 150, 130)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _upload_files():
    return sorted(p.name for p in Path(settings.UPLOAD_DIR).glob("*") if p.is_file())


@pytest.fixture(autouse=True)
def _reset_preview_cache():
    experimental_preview.reset_cache()
    yield
    experimental_preview.reset_cache()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PREVIEW_ENABLED", True)
    monkeypatch.setattr(settings, "APP_ENV", "development")
    monkeypatch.setattr(settings, "MODEL_MANIFEST_PATH", str(MANIFEST))
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PATH", str(REAL_MODEL))


# ---------------------------------------------------------------------------
# Disabled by default
# ---------------------------------------------------------------------------


def test_flag_defaults_to_disabled():
    assert Settings.model_fields["EXPERIMENTAL_MODEL_PREVIEW_ENABLED"].default is False
    assert Settings.model_fields["AI_SERVICE_TYPE"].default == "mock"


@pytest.mark.asyncio
async def test_status_reports_disabled_by_default(async_client: AsyncClient):
    response = await async_client.get(STATUS)
    assert response.status_code == 200
    assert response.json()["enabled"] is False


@pytest.mark.asyncio
async def test_endpoint_returns_404_when_disabled(async_client: AsyncClient, auth_headers: dict):
    before = _upload_files()
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 404
    assert _upload_files() == before


@pytest.mark.asyncio
async def test_endpoint_hidden_when_disabled_even_without_auth(async_client: AsyncClient):
    response = await async_client.post(ENDPOINT, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert response.status_code == 404


def test_endpoint_not_in_openapi_schema_by_default():
    # include_in_schema is evaluated at import time from the (default) settings.
    paths = app.openapi()["paths"]
    assert ENDPOINT not in paths
    assert STATUS in paths


# ---------------------------------------------------------------------------
# Refused in production
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field,value", [("APP_ENV", "production"), ("APP_ENV", "prod"), ("AI_SERVICE_TYPE", "production")])
@pytest.mark.asyncio
async def test_refused_in_production(enabled, monkeypatch, async_client, auth_headers, field, value):
    monkeypatch.setattr(settings, field, value)
    if field == "AI_SERVICE_TYPE":
        app.dependency_overrides.pop(get_inference_service, None)

    status_resp = await async_client.get(STATUS)
    assert status_resp.json()["enabled"] is False
    assert "production" in status_resp.json()["reason"]

    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 403
    assert "production" in response.json()["detail"]


def test_experimental_flag_does_not_weaken_production_gate(enabled, monkeypatch):
    monkeypatch.setattr(settings, "AI_SERVICE_TYPE", "production")
    get_inference_service.cache_clear()
    try:
        with pytest.raises(ModelGateError):
            get_inference_service()
    finally:
        get_inference_service.cache_clear()


# ---------------------------------------------------------------------------
# Enabled: auth, validation and safe failures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_when_enabled(enabled, async_client):
    body = (await async_client.get(STATUS)).json()
    assert body["enabled"] is True
    assert body["warning"] == "Experimental result. Not clinically validated. Not a medical diagnosis."


@pytest.mark.asyncio
async def test_requires_authentication_when_enabled(enabled, async_client):
    response = await async_client.post(ENDPOINT, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert response.status_code in (401, 403)


@pytest.mark.parametrize(
    "filename,content,mime",
    [
        ("fake.jpg", b"not an image", "image/jpeg"),
        ("doc.pdf", b"%PDF-1.4", "application/pdf"),
        ("empty.jpg", b"", "image/jpeg"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_uploads_are_rejected(enabled, async_client, auth_headers, filename, content, mime):
    response = await async_client.post(ENDPOINT, headers=auth_headers, files={"file": (filename, content, mime)})
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_missing_model_file_returns_503(enabled, monkeypatch, tmp_path, async_client, auth_headers):
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PATH", str(tmp_path / "weighted_mobilenetv2_best.keras"))
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 503
    assert "Model file not found" in response.json()["detail"]


@pytest.mark.asyncio
async def test_tampered_model_file_returns_503(enabled, monkeypatch, tmp_path, async_client, auth_headers):
    fake = tmp_path / "weighted_mobilenetv2_best.keras"
    fake.write_bytes(b"not the real model")
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PATH", str(fake))
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 503
    assert "SHA-256" in response.json()["detail"]


@pytest.mark.asyncio
async def test_non_manifest_model_file_returns_503(enabled, monkeypatch, tmp_path, async_client, auth_headers):
    other = tmp_path / "finetuned_mobilenetv2_best.keras"
    other.write_bytes(b"x")
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PATH", str(other))
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 503
    assert "not the manifest model" in response.json()["detail"]


@pytest.mark.skipif(HAS_KERAS, reason="Only meaningful when Keras/TensorFlow are not installed")
@pytest.mark.skipif(not REAL_MODEL.is_file(), reason="Model file not present locally")
@pytest.mark.asyncio
async def test_missing_tensorflow_returns_503(enabled, async_client, auth_headers):
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 503
    assert "TensorFlow/Keras are not installed" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Real model (venv-ml only)
# ---------------------------------------------------------------------------

needs_real_model = pytest.mark.skipif(
    not (HAS_KERAS and REAL_MODEL.is_file()), reason="Requires Keras/TensorFlow and the model file (venv-ml)"
)


def _assert_valid_preview(body: dict):
    assert body["experimental"] is True
    assert body["clinically_validated"] is False
    assert body["saved"] is False
    assert body["warning"] == "Experimental result. Not clinically validated. Not a medical diagnosis."
    assert 0.0 <= body["raw_output"] <= 1.0
    assert body["raw_output_semantics"] == "sigmoid P(non_eczema)"
    assert body["provisional_threshold"] == 0.6
    assert body["threshold_status"] == "candidate"
    expected = (
        "eczema_training_class_indicated"
        if body["raw_output"] < body["provisional_threshold"]
        else "eczema_training_class_not_indicated"
    )
    assert body["provisional_training_class_indication"] == expected
    assert body["preprocessing"]["scaling"] == "mobilenet_v2"
    assert body["preprocessing_status"].startswith("candidate")
    assert not (FORBIDDEN_KEYS & set(body))


@needs_real_model
@pytest.mark.asyncio
async def test_real_model_preview_returns_raw_output_and_saves_nothing(
    enabled, async_client, auth_headers, mock_mongodb
):
    uploads_before = _upload_files()
    response = await async_client.post(
        ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}
    )
    assert response.status_code == 200, response.text
    _assert_valid_preview(response.json())
    assert await mock_mongodb.assessments.count_documents({}) == 0
    assert _upload_files() == uploads_before


@needs_real_model
@pytest.mark.skipif(SAMPLE_DATASET_IMAGE is None, reason="Dataset images not present locally")
@pytest.mark.asyncio
async def test_real_model_preview_on_dataset_image_is_deterministic(enabled, async_client, auth_headers):
    data = SAMPLE_DATASET_IMAGE.read_bytes()
    first = await async_client.post(ENDPOINT, headers=auth_headers, files={"file": ("a.jpg", data, "image/jpeg")})
    second = await async_client.post(ENDPOINT, headers=auth_headers, files={"file": ("a.jpg", data, "image/jpeg")})
    assert first.status_code == second.status_code == 200
    _assert_valid_preview(first.json())
    assert first.json()["raw_output"] == pytest.approx(second.json()["raw_output"], abs=1e-6)


@needs_real_model
@pytest.mark.asyncio
async def test_real_model_is_loaded_once(enabled, async_client, auth_headers):
    for _ in range(2):
        r = await async_client.post(ENDPOINT, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
        assert r.status_code == 200
    first = experimental_preview.get_loaded_preview()
    assert experimental_preview.get_loaded_preview() is first


# ---------------------------------------------------------------------------
# Normal flow unaffected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_assessments_stay_mock_when_preview_enabled(
    enabled, async_client, auth_headers, sample_image_bytes, mock_mongodb
):
    response = await async_client.post(
        "/api/v1/assessments/analyze",
        headers=auth_headers,
        files={"file": ("scan.jpg", sample_image_bytes, "image/jpeg")},
        data={"symptoms": "Itching"},
    )
    assert response.status_code == 201
    assert response.json()["ai_result"]["is_mock"] is True
    history = await async_client.get("/api/v1/assessments", headers=auth_headers)
    assert history.json()["total"] == 1
