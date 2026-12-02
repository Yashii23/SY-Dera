from datetime import datetime, timezone
from fastapi import APIRouter
from app.config import settings
from app.database import db_manager
from app.services.model_service.factory import get_inference_service
from app.services.model_service.model_gate import ModelGateError
from app.services.model_service.preprocessing import MissingDependencyError

router = APIRouter(prefix="/api/v1/health", tags=["Health"])


def _model_status() -> dict:
    """Describe the real-model status without loading anything in mock mode."""
    if (settings.AI_SERVICE_TYPE or "").strip().lower() != "production":
        return {"status": "not_in_use"}
    try:
        service = get_inference_service()
    except ModelGateError as exc:
        return {"status": "unavailable", "reasons": exc.reasons}
    except MissingDependencyError as exc:
        return {"status": "unavailable", "reasons": [str(exc)]}
    describe = getattr(service, "describe", None)
    return describe() if callable(describe) else {"status": "loaded"}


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
            "model": _model_status(),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
