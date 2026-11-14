import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_user_registration_success(async_client: AsyncClient):
    payload = {
        "email": "newuser@example.com",
        "password": "SecurePassword123!",
        "full_name": "New Tester",
    }
    response = await async_client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert data["email"] == "newuser@example.com"
    assert data["full_name"] == "New Tester"
    assert "id" in data
    # Ensure password hash is NEVER leaked in response
    assert "password" not in data
    assert "password_hash" not in data


@pytest.mark.asyncio
async def test_user_registration_duplicate_email(async_client: AsyncClient, test_user):
    payload = {
        "email": test_user["email"],
        "password": "AnotherPassword123!",
        "full_name": "Duplicate Tester",
    }
    response = await async_client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 400
    assert "already exists" in response.json()["detail"]


@pytest.mark.asyncio
async def test_user_registration_short_password(async_client: AsyncClient):
    payload = {
        "email": "shortpw@example.com",
        "password": "short",
        "full_name": "Short Password",
    }
    response = await async_client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_user_login_success(async_client: AsyncClient, test_user):
    payload = {
        "email": test_user["email"],
        "password": "ValidPassword123!",
    }
    response = await async_client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["expires_in_minutes"] > 0


@pytest.mark.asyncio
async def test_user_login_wrong_password(async_client: AsyncClient, test_user):
    payload = {
        "email": test_user["email"],
        "password": "WrongPassword999!",
    }
    response = await async_client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 401
    assert "Incorrect email or password" in response.json()["detail"]


@pytest.mark.asyncio
async def test_user_login_nonexistent_email(async_client: AsyncClient):
    payload = {
        "email": "nonexistent@example.com",
        "password": "Password123!",
    }
    response = await async_client.post("/api/v1/auth/login", json=payload)
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_get_me_authenticated(async_client: AsyncClient, auth_headers, test_user):
    response = await async_client.get("/api/v1/auth/me", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == test_user["id"]
    assert data["email"] == test_user["email"]


@pytest.mark.asyncio
async def test_get_me_unauthenticated(async_client: AsyncClient):
    response = await async_client.get("/api/v1/auth/me")
    assert response.status_code in {401, 403}


@pytest.mark.asyncio
async def test_get_me_invalid_token(async_client: AsyncClient):
    headers = {"Authorization": "Bearer invalid.token.payload"}
    response = await async_client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_update_and_restore_preferences(async_client: AsyncClient, auth_headers):
    # 1. Update preferences
    pref_payload = {
        "theme": "dark",
        "language": "en",
        "notifications": False,
        "treatment_reminders": True,
        "onboarding_completed": True,
    }
    put_res = await async_client.put("/api/v1/auth/preferences", json=pref_payload, headers=auth_headers)
    assert put_res.status_code == 200
    data = put_res.json()
    assert data["onboarding_completed"] is True
    assert data["preferences"]["theme"] == "dark"
    assert data["preferences"]["notifications"] is False

    # 2. Verify restored on /me
    me_res = await async_client.get("/api/v1/auth/me", headers=auth_headers)
    assert me_res.status_code == 200
    me_data = me_res.json()
    assert me_data["onboarding_completed"] is True
    assert me_data["preferences"]["theme"] == "dark"


@pytest.mark.asyncio
async def test_update_profile(async_client: AsyncClient, auth_headers):
    update_payload = {
        "full_name": "Updated Name",
        "skin_type": "Sensitive",
        "onboarding_completed": True,
    }
    put_res = await async_client.put("/api/v1/auth/profile", json=update_payload, headers=auth_headers)
    assert put_res.status_code == 200
    data = put_res.json()
    assert data["full_name"] == "Updated Name"
    assert data["onboarding_completed"] is True
    assert data["profile"]["skin_type"] == "Sensitive"
