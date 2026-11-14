from datetime import datetime, timezone
from typing import Any, Dict
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from app.database import get_database
from app.schemas.user import (
    PreferencesUpdate,
    ProfileUpdate,
    Token,
    UserLogin,
    UserRegister,
    UserResponse,
)
from app.services.auth_service import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.utils.dependencies import get_current_user

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    description="Create a new account with email, strong password, and optional full name.",
)
async def register(payload: UserRegister):
    db = get_database()
    email_clean = payload.email.lower().strip()

    # Check for existing account
    existing = await db.users.find_one({"email": email_clean})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An account with this email address already exists.",
        )

    # Securely hash password
    password_hash = hash_password(payload.password)
    now = datetime.now(timezone.utc)

    user_doc = {
        "email": email_clean,
        "password_hash": password_hash,
        "full_name": payload.full_name.strip() if payload.full_name else None,
        "created_at": now,
        "onboarding_completed": False,
        "preferences": {
            "theme": "light",
            "language": "en",
            "notifications": True,
            "treatment_reminders": True,
        },
        "profile": {
            "skin_type": payload.skin_type or None,
        },
    }

    result = await db.users.insert_one(user_doc)

    return UserResponse(
        id=str(result.inserted_id),
        email=user_doc["email"],
        full_name=user_doc["full_name"],
        created_at=user_doc["created_at"],
        onboarding_completed=False,
        profile=user_doc["profile"],
        preferences=user_doc["preferences"],
    )


@router.post(
    "/login",
    response_model=Token,
    summary="Authenticate and receive JWT token",
    description="Submit email and password to receive a Bearer JWT access token.",
)
async def login(payload: UserLogin):
    db = get_database()
    email_clean = payload.email.lower().strip()

    user = await db.users.find_one({"email": email_clean})
    if not user or not verify_password(payload.password, user.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id_str = str(user["_id"])
    access_token = create_access_token(user_id=user_id_str, email=user["email"])

    # Update last_login timestamp
    last_login_dt = datetime.now(timezone.utc)
    await db.users.update_one(
        {"_id": user["_id"]},
        {"$set": {"last_login": last_login_dt}},
    )

    from app.config import settings

    user_response = UserResponse(
        id=user_id_str,
        email=user["email"],
        full_name=user.get("full_name"),
        created_at=user.get("created_at") or last_login_dt,
        last_login=last_login_dt,
        onboarding_completed=user.get("onboarding_completed", False),
        profile=user.get("profile"),
        preferences=user.get("preferences") or {},
    )

    return Token(
        access_token=access_token,
        token_type="bearer",
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=user_response,
    )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current authenticated user profile",
    description="Retrieve account details for the currently logged-in user.",
)
async def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return UserResponse(
        id=current_user["id"],
        email=current_user["email"],
        full_name=current_user.get("full_name"),
        created_at=current_user.get("created_at") or datetime.now(timezone.utc),
        last_login=current_user.get("last_login"),
        onboarding_completed=current_user.get("onboarding_completed", False),
        profile=current_user.get("profile"),
        preferences=current_user.get("preferences") or {},
    )


@router.put(
    "/preferences",
    response_model=UserResponse,
    summary="Update authenticated user preferences",
    description="Save preferences (theme, language, reminders, onboarding) against the authenticated user.",
)
async def update_preferences(
    payload: PreferencesUpdate,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    db = get_database()
    current_prefs = dict(current_user.get("preferences") or {})
    payload_data = payload.model_dump(exclude_unset=True)

    extra_prefs = payload_data.pop("extra", None) or {}
    for k, v in payload_data.items():
        if k != "onboarding_completed" and v is not None:
            current_prefs[k] = v
    if extra_prefs:
        current_prefs.update(extra_prefs)

    set_fields: Dict[str, Any] = {"preferences": current_prefs}
    if payload.onboarding_completed is not None:
        set_fields["onboarding_completed"] = bool(payload.onboarding_completed)

    await db.users.update_one(
        {"_id": ObjectId(current_user["id"])},
        {"$set": set_fields},
    )

    updated = await db.users.find_one({"_id": ObjectId(current_user["id"])})
    return UserResponse(
        id=current_user["id"],
        email=updated["email"],
        full_name=updated.get("full_name"),
        created_at=updated.get("created_at") or datetime.now(timezone.utc),
        last_login=updated.get("last_login"),
        onboarding_completed=updated.get("onboarding_completed", False),
        profile=updated.get("profile"),
        preferences=updated.get("preferences") or {},
    )


@router.put(
    "/profile",
    response_model=UserResponse,
    summary="Update authenticated user profile",
    description="Update profile details such as full name or skin type.",
)
async def update_profile(
    payload: ProfileUpdate,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    db = get_database()
    set_fields: Dict[str, Any] = {}

    if payload.full_name is not None:
        set_fields["full_name"] = payload.full_name.strip()
    if payload.onboarding_completed is not None:
        set_fields["onboarding_completed"] = bool(payload.onboarding_completed)
    if payload.skin_type is not None:
        prof = dict(current_user.get("profile") or {})
        prof["skin_type"] = payload.skin_type
        set_fields["profile"] = prof
    if payload.profile is not None:
        prof = dict(current_user.get("profile") or {})
        prof.update(payload.profile)
        set_fields["profile"] = prof

    if set_fields:
        await db.users.update_one(
            {"_id": ObjectId(current_user["id"])},
            {"$set": set_fields},
        )

    updated = await db.users.find_one({"_id": ObjectId(current_user["id"])})
    return UserResponse(
        id=current_user["id"],
        email=updated["email"],
        full_name=updated.get("full_name"),
        created_at=updated.get("created_at") or datetime.now(timezone.utc),
        last_login=updated.get("last_login"),
        onboarding_completed=updated.get("onboarding_completed", False),
        profile=updated.get("profile"),
        preferences=updated.get("preferences") or {},
    )
