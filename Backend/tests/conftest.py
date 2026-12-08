import asyncio
import io
from typing import AsyncGenerator
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from mongomock_motor import AsyncMongoMockClient
from PIL import Image

from app.config import settings
from app.database import db_manager
from app.main import app
from app.services.auth_service import create_access_token, hash_password
from app.services.model_service.factory import get_inference_service
from app.services.model_service.mock_service import MockInferenceService


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test case."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def force_mock_inference(monkeypatch):
    """
    Pin every test to the development MockInferenceService, independent of the
    AI_SERVICE_TYPE value in the local .env file. This keeps the suite runnable
    without any ML framework or trained model weights installed.
    """
    monkeypatch.setattr(settings, "AI_SERVICE_TYPE", "mock")
    # Experimental preview is off unless a test enables it explicitly.
    monkeypatch.setattr(settings, "EXPERIMENTAL_MODEL_PREVIEW_ENABLED", False)
    # Image-quality check is off unless a test enables it explicitly.
    monkeypatch.setattr(settings, "IMAGE_QUALITY_CHECK_ENABLED", False)
    app.dependency_overrides[get_inference_service] = MockInferenceService
    yield
    app.dependency_overrides.pop(get_inference_service, None)


@pytest_asyncio.fixture(autouse=True)
async def mock_mongodb():
    """Inject an in-memory AsyncMongoMockClient for test database isolation."""
    mock_client = AsyncMongoMockClient()
    mock_db = mock_client["test_sy_dera_db"]

    # Point db_manager to the mock database
    original_client = db_manager.client
    original_db = db_manager.db

    db_manager.client = mock_client
    db_manager.db = mock_db

    # Create test indexes
    await mock_db.users.create_index("email", unique=True)
    await mock_db.assessments.create_index("user_id")
    await mock_db.diary_entries.create_index("user_id")
    await mock_db.diary_entries.create_index([("user_id", 1), ("created_at", -1)])

    yield mock_db

    # Teardown
    db_manager.client = original_client
    db_manager.db = original_db


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP client targeting the FastAPI application."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest_asyncio.fixture
async def test_user(mock_mongodb):
    """Seed a test user into the mock database."""
    user_doc = {
        "email": "tester@example.com",
        "password_hash": hash_password("ValidPassword123!"),
        "full_name": "Test User",
        "created_at": "2026-10-20T10:00:00Z",
    }
    result = await mock_mongodb.users.insert_one(user_doc)
    user_id = str(result.inserted_id)
    return {
        "id": user_id,
        "email": user_doc["email"],
        "full_name": user_doc["full_name"],
    }


@pytest.fixture
def auth_headers(test_user) -> dict:
    """Generate Authorization header with valid JWT Bearer token for the test user."""
    token = create_access_token(user_id=test_user["id"], email=test_user["email"])
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture
async def other_user(mock_mongodb):
    """Seed a second test user to verify user isolation and unauthorized access prevention."""
    user_doc = {
        "email": "other_user@example.com",
        "password_hash": hash_password("OtherPassword123!"),
        "full_name": "Other User",
        "created_at": "2026-10-21T10:00:00Z",
    }
    result = await mock_mongodb.users.insert_one(user_doc)
    user_id = str(result.inserted_id)
    return {
        "id": user_id,
        "email": user_doc["email"],
        "full_name": user_doc["full_name"],
    }


@pytest.fixture
def other_auth_headers(other_user) -> dict:
    """Generate Authorization header with valid JWT Bearer token for the second test user."""
    token = create_access_token(user_id=other_user["id"], email=other_user["email"])
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def sample_image_bytes() -> bytes:
    """Generate a valid in-memory RGB JPEG image for testing."""
    img = Image.new("RGB", (200, 200), color=(180, 220, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Generate a valid in-memory PNG image for testing."""
    img = Image.new("RGB", (150, 150), color=(200, 180, 190))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
