from datetime import datetime, timezone
from fastapi import APIRouter
from app.config import settings
from app.database import db_manager

router = APIRouter(prefix="/api/v1/health", tags=["Health"])


@router.get(
    "",
    summary="Service Health Check",
    description="Check the operational status of the SY-Dera API and MongoDB connection.",
)
async def check_health():
    db_status = "disconnected"
    if db_manager.client is not None:
        try:
            await db_manager.client.admin.command("ping")
            db_status = "connected"
        except Exception:
            db_status = "unreachable"

    overall_status = "healthy" if db_status == "connected" else "degraded"

    return {
        "status": overall_status,
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "database": {
            "status": db_status,
            "database_name": settings.DATABASE_NAME,
        },
        "ai_service": {
            "type": settings.AI_SERVICE_TYPE,
            "is_mock": settings.AI_SERVICE_TYPE == "mock",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
