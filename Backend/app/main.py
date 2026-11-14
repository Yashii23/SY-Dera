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
from app.routes.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager handling startup initialization and shutdown teardown."""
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
        "**Note**: AI inference responses currently use a mock development service "
        "labeled with `is_mock=True` and are not intended for clinical medical diagnoses."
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
