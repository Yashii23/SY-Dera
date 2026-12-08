"""
Tests for the experimental image-quality check and its integration into the assessment flow.

* Without TensorFlow (default venv): feature flag, rule-based low-resolution rejection,
  validation errors, model-unavailable handling, and proof that rejected images are not
  saved and never reach the inference service (a spy replaces the normal mock service
  only to record whether it was called; it produces no quality output).
* With TensorFlow + the trained model (venv-ml): behaviour of the real quality CNN on
  clear and deliberately degraded versions of held-out TEST-split images.
"""
import importlib.util
import io
import json
from pathlib import Path

import pytest
from httpx import AsyncClient
from PIL import Image, ImageFilter

from app.config import Settings, settings
from app.main import app
from app.services.model_service import experimental_preview
from app.services.model_service.factory import get_inference_service
from app.services.model_service.mock_service import MockInferenceService
from app.services.quality_service import service as quality_service

BACKEND = Path(__file__).resolve().parents[1]
MODEL = BACKEND / "models" / "image_quality_cnn.keras"
MANIFEST = BACKEND / "models" / "image_quality_manifest.json"
DATASET = BACKEND.parent / "Model" / "quality_dataset"
HAS_KERAS = importlib.util.find_spec("keras") is not None
HAS_REAL_MODEL = HAS_KERAS and MODEL.is_file() and MANIFEST.is_file()

CHECK = "/api/v1/image-quality/check"
STATUS = "/api/v1/image-quality/status"
ANALYZE = "/api/v1/assessments/analyze"


def _jpeg(size=(640, 480), color=(190, 150, 130), arr=None) -> bytes:
    img = Image.fromarray(arr) if arr is not None else Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _uploads():
    return sorted(p.name for p in Path(settings.UPLOAD_DIR).glob("*") if p.is_file())


class SpyInferenceService(MockInferenceService):
    calls = 0

    async def analyze_image(self, image_bytes, metadata):
        SpyInferenceService.calls += 1
        return await super().analyze_image(image_bytes, metadata)


@pytest.fixture(autouse=True)
def _reset():
    quality_service.reset_quality_service()
    experimental_preview.reset_cache()
    SpyInferenceService.calls = 0
    yield
    quality_service.reset_quality_service()
    experimental_preview.reset_cache()


@pytest.fixture
def spy_inference():
    app.dependency_overrides[get_inference_service] = SpyInferenceService
    yield SpyInferenceService


@pytest.fixture
def quality_on(monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_QUALITY_CHECK_ENABLED", True)
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MODEL_PATH", str(MODEL))
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MANIFEST_PATH", str(MANIFEST))
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MIN_SIDE_PX", 224)


@pytest.fixture
def quality_model_missing(quality_on, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MODEL_PATH", str(tmp_path / "missing.keras"))


# ---------------------------------------------------------------------------
# Disabled by default: nothing changes
# ---------------------------------------------------------------------------


def test_flag_defaults_to_disabled():
    assert Settings.model_fields["IMAGE_QUALITY_CHECK_ENABLED"].default is False


@pytest.mark.asyncio
async def test_status_reports_disabled(async_client: AsyncClient):
    body = (await async_client.get(STATUS)).json()
    assert body["enabled"] is False
    assert body["experimental"] is True


@pytest.mark.asyncio
async def test_check_endpoint_hidden_when_disabled(async_client, auth_headers):
    r = await async_client.post(CHECK, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_analyze_unchanged_when_disabled(async_client, auth_headers, spy_inference):
    tiny = _jpeg(size=(100, 80))  # would be rejected if the check were on
    r = await async_client.post(ANALYZE, headers=auth_headers, files={"file": ("x.jpg", tiny, "image/jpeg")})
    assert r.status_code == 201
    assert r.json()["image_quality"] is None
    assert spy_inference.calls == 1


# ---------------------------------------------------------------------------
# Enabled: validation, rule-based rejection, safe failures (no TensorFlow needed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_requires_auth(quality_on, async_client):
    r = await async_client.post(CHECK, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code in (401, 403)


@pytest.mark.parametrize(
    "name,content,mime,expect",
    [
        ("bad.jpg", b"this is not an image", "image/jpeg", "invalid or corrupted"),
        ("doc.pdf", b"%PDF-1.4", "application/pdf", "Allowed formats"),
        ("empty.jpg", b"", "image/jpeg", "empty"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_uploads_rejected_before_quality_check(quality_on, async_client, auth_headers, name, content, mime, expect):
    r = await async_client.post(CHECK, headers=auth_headers, files={"file": (name, content, mime)})
    assert r.status_code == 400
    assert expect.lower() in r.json()["detail"].lower()


@pytest.mark.asyncio
async def test_low_resolution_rule_rejects_without_model(quality_model_missing, async_client, auth_headers):
    r = await async_client.post(CHECK, headers=auth_headers, files={"file": ("x.jpg", _jpeg(size=(200, 150)), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "REJECTED"
    assert body["issue"] == "low_resolution"
    assert body["method"] == "rule"
    assert body["guidance"] == "Please upload a higher-resolution image."
    assert body["model_class_probabilities"] is None


@pytest.mark.asyncio
async def test_rejected_image_is_not_saved_and_not_analysed(
    quality_model_missing, async_client, auth_headers, spy_inference, mock_mongodb
):
    before = _uploads()
    r = await async_client.post(ANALYZE, headers=auth_headers, files={"file": ("x.jpg", _jpeg(size=(120, 90)), "image/jpeg")})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["code"] == "image_quality_rejected"
    assert detail["image_quality"]["status"] == "REJECTED"
    assert detail["image_quality"]["issue"] == "low_resolution"
    assert spy_inference.calls == 0
    assert await mock_mongodb.assessments.count_documents({}) == 0
    assert _uploads() == before


@pytest.mark.asyncio
async def test_model_unavailable_fails_safely(quality_model_missing, async_client, auth_headers, spy_inference, mock_mongodb):
    before = _uploads()
    check = await async_client.post(CHECK, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert check.status_code == 503
    analyze = await async_client.post(ANALYZE, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert analyze.status_code == 503
    assert "Nothing was saved" in analyze.json()["detail"]
    assert spy_inference.calls == 0
    assert await mock_mongodb.assessments.count_documents({}) == 0
    assert _uploads() == before


@pytest.mark.asyncio
async def test_manifest_hash_mismatch_fails_safely(quality_on, monkeypatch, tmp_path, async_client, auth_headers):
    fake = tmp_path / "image_quality_cnn.keras"
    fake.write_bytes(b"not the trained model")
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MODEL_PATH", str(fake))
    r = await async_client.post(CHECK, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 503


@pytest.mark.asyncio
async def test_missing_manifest_fails_safely(quality_on, monkeypatch, tmp_path, async_client, auth_headers):
    monkeypatch.setattr(settings, "IMAGE_QUALITY_MANIFEST_PATH", str(tmp_path / "nope.json"))
    r = await async_client.post(CHECK, headers=auth_headers, files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 503


@pytest.mark.asyncio
async def test_rejected_image_never_reaches_experimental_eczema_model(
    quality_model_missing, monkeypatch, async_client, auth_headers
):
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PREVIEW_ENABLED", True)
    monkeypatch.setattr(settings, "APP_ENV", "development")
    r = await async_client.post(
        "/api/v1/experimental/model-preview", headers=auth_headers,
        files={"file": ("x.jpg", _jpeg(size=(150, 150)), "image/jpeg")},
    )
    assert r.status_code == 422
    assert r.json()["detail"]["image_quality"]["issue"] == "low_resolution"
    assert experimental_preview._cached is None  # the eczema model was never loaded


@pytest.mark.asyncio
async def test_health_reports_image_quality(async_client):
    body = (await async_client.get("/api/v1/health")).json()
    assert body["image_quality"]["enabled"] is False
    assert body["image_quality"]["experimental"] is True


# ---------------------------------------------------------------------------
# Real quality CNN (venv-ml + trained model + held-out test-split images)
# ---------------------------------------------------------------------------

needs_model = pytest.mark.skipif(not HAS_REAL_MODEL, reason="Requires TensorFlow and the trained quality model (venv-ml)")


def _test_originals(n=20):
    import csv
    import numpy as np
    manifest = DATASET / "manifest.csv"
    if not manifest.is_file():
        pytest.skip("Quality dataset not present locally")
    rows = [m for m in csv.DictReader(open(manifest, encoding="utf-8"))
            if m["split"] == "test" and m["label"] == "acceptable" and m["subtype"] == "original"]
    return [np.asarray(Image.open(DATASET / m["path"]).convert("RGB")) for m in rows[:n]]


def _degraded_variants(arr):
    import sys
    import numpy as np
    sys.path.insert(0, str(BACKEND / "ml" / "image_quality"))
    from degradations import finger_obstruction  # noqa: E402
    rng = np.random.default_rng(1)
    return {
        "blurry": np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(4))),
        "dark": np.clip(arr.astype(np.float32) * 0.12, 0, 255).astype(np.uint8),
        "overexposed": np.clip(arr.astype(np.float32) * 3.0 + 30, 0, 255).astype(np.uint8),
        "low_resolution": np.asarray(Image.fromarray(arr).resize((24, 24), Image.Resampling.BOX).resize((224, 224), Image.Resampling.NEAREST)),
        "obstructed": finger_obstruction(arr, rng)[0],
    }


def _check_sync(arr):
    return quality_service.get_quality_service().check_sync(_jpeg(arr=arr))


@needs_model
def test_manifest_matches_model_file():
    from app.services.model_service.model_gate import sha256_file
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["model_sha256"] == sha256_file(MODEL)
    assert data["classes"][0] == "acceptable"
    assert data["status"] == "experimental"


@needs_model
def test_clear_held_out_images_are_mostly_accepted(quality_on):
    results = [_check_sync(a) for a in _test_originals()]
    accepted = sum(r.acceptable for r in results) / len(results)
    assert accepted >= 0.7, f"only {accepted:.0%} of clear held-out images accepted"
    for r in results:
        assert r.method == "cnn"
        assert set(r.model_class_probabilities) == set(json.loads(MANIFEST.read_text())["classes"])


@needs_model
@pytest.mark.parametrize("kind,allowed_issues", [
    ("blurry", {"blurry"}),
    ("dark", {"underexposed", "poor_lighting"}),
    ("overexposed", {"overexposed"}),
    ("low_resolution", {"low_resolution", "blurry"}),
    ("obstructed", {"obstructed"}),
])
def test_strongly_degraded_images_are_rejected(quality_on, kind, allowed_issues):
    results = [_check_sync(_degraded_variants(a)[kind]) for a in _test_originals()]
    rejected = [r for r in results if not r.acceptable]
    assert len(rejected) / len(results) >= 0.8, f"{kind}: only {len(rejected)}/{len(results)} rejected"
    right_reason = sum(r.issue.value in allowed_issues for r in rejected) / max(len(rejected), 1)
    assert right_reason >= 0.7, f"{kind}: reason correct for only {right_reason:.0%}"


@needs_model
@pytest.mark.asyncio
async def test_new_upload_after_rejection_proceeds(quality_on, async_client, auth_headers, spy_inference, mock_mongodb):
    originals = _test_originals(20)
    clear = next((a for a in originals if _check_sync(a).acceptable), None)
    assert clear is not None
    blurred = _degraded_variants(clear)["blurry"]
    assert not _check_sync(blurred).acceptable

    first = await async_client.post(ANALYZE, headers=auth_headers, files={"file": ("a.jpg", _jpeg(arr=blurred), "image/jpeg")})
    assert first.status_code == 422
    assert spy_inference.calls == 0

    second = await async_client.post(ANALYZE, headers=auth_headers, files={"file": ("b.jpg", _jpeg(arr=clear), "image/jpeg")})
    assert second.status_code == 201
    body = second.json()
    assert body["image_quality"]["status"] == "ACCEPTABLE"
    assert body["ai_result"]["is_mock"] is True
    assert spy_inference.calls == 1
    assert await mock_mongodb.assessments.count_documents({}) == 1
    stored = await mock_mongodb.assessments.find_one({})
    assert stored["image_quality"]["status"] == "ACCEPTABLE"
