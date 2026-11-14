import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_root_endpoint(async_client: AsyncClient):
    response = await async_client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["app_name"] == "SY-Dera API"
    assert "documentation" in data
    assert data["is_mock"] is True
    assert "Not a medical diagnosis" in data["disclaimer"]


@pytest.mark.asyncio
async def test_health_check_endpoint(async_client: AsyncClient):
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in {"healthy", "degraded"}
    assert "database" in data
    assert "ai_service" in data
    assert data["ai_service"]["is_mock"] is True
