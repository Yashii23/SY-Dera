import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import close_database_connection, connect_to_database
from app.routes.assessments import router as assessments_router
from app.routes.auth import router as auth_router
from app.routes.diary import router as diary_router
from app.routes.experimental import router as experimental_router
from app.routes.health import router as health_router
from app.routes.image_quality import router as image_quality_router
from app.services.model_service.experimental_preview import production_block_reason
from app.services.model_service.factory import get_inference_service
from app.services.model_service.model_gate import ModelGateError
from app.services.model_service.preprocessing import MissingDependencyError

logger = logging.getLogger("sy_dera.main")


def _is_production_mode() -> bool:
    return (settings.AI_SERVICE_TYPE or "").strip().lower() == "production"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager handling startup initialization and shutdown teardown."""
    # In production mode, evaluate the model gate and load the model before serving.
    # If validation is missing or unsuccessful, startup fails with an explicit error
    # instead of serving unvalidated predictions or silently using the mock.
    if _is_production_mode():
        try:
            get_inference_service()
        except (ModelGateError, MissingDependencyError) as exc:
            logger.error("Refusing to start in production AI mode: %s", exc)
            raise

    if settings.EXPERIMENTAL_MODEL_PREVIEW_ENABLED:
        if production_block_reason():
            logger.warning(
                "EXPERIMENTAL_MODEL_PREVIEW_ENABLED is set but ignored in production (%s).",
                production_block_reason(),
            )
        else:
            logger.warning(
                "DEVELOPMENT ONLY: experimental model preview enabled at "
                "POST /api/v1/experimental/model-preview (not clinically validated)."
            )

    # Ensure upload directory exists
    upload_path = Path(settings.UPLOAD_DIR)
    upload_path.mkdir(parents=True, exist_ok=True)

    # Connect to MongoDB
    await connect_to_database()

    yield

    # Disconnect from MongoDB
    await close_database_connection()


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "SY-Dera Backend API - AI-assisted eczema image analysis and tracking service.\n\n"
        "**Note**: By default, AI inference responses use a mock development service "
        "labeled with `is_mock=True`. Real model inference is only available after the "
        "production gate (validated preprocessing and model) passes. No response is a "
        "clinical or medical diagnosis."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS Middleware - allows frontend applications (Live Server, Vite, React, etc.) to communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS if isinstance(settings.ALLOWED_ORIGINS, list) else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount local uploads directory for serving uploaded scan images
upload_dir = Path(settings.UPLOAD_DIR)
upload_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(upload_dir)), name="uploads")

# Include Routers
app.include_router(health_router)
app.include_router(auth_router)
app.include_router(assessments_router)
app.include_router(diary_router)
# Development-only experimental preview. Endpoint returns 404 unless explicitly enabled
# and 403 in production; it never affects /assessments or the production gate.
app.include_router(experimental_router)
# Experimental image-quality check (separate CNN). Gates /assessments/analyze only when
# IMAGE_QUALITY_CHECK_ENABLED=true.
app.include_router(image_quality_router)


@app.get("/", tags=["Root"])
async def root():
    """Welcome endpoint with service information and quick links."""
    return {
        "app_name": settings.APP_NAME,
        "version": "1.0.0",
        "documentation": "/docs",
        "health_check": "/api/v1/health",
        "ai_service_mode": settings.AI_SERVICE_TYPE,
        "is_mock": settings.AI_SERVICE_TYPE == "mock",
        "disclaimer": "Development prototype service. Not a medical diagnosis tool.",
    }


@app.exception_handler(ModelGateError)
@app.exception_handler(MissingDependencyError)
async def ai_service_unavailable_handler(request: Request, exc: Exception):
    """Production AI inference requested but not permitted / not available."""
    logger.error("AI inference unavailable: %s", exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "AI image analysis is currently unavailable because the production model "
                "has not passed validation. No assessment was saved."
            )
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch unhandled exceptions and format a clean JSON response."""
    # Don't expose internal stack traces in production
    if settings.DEBUG:
        detail_msg = str(exc)
    else:
        detail_msg = "An unexpected internal server error occurred."
    return JSONResponse(
        status_code=500,
        content={"detail": detail_msg},
    )
