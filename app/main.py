"""FastAPI Application Factory for Satellite Land-Use Classifier."""

from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routes.health import router as health_router
from app.routes.predict import router as predict_router
from app.services.model_service import ModelService
from scripts.download_models import ensure_models, get_configured_models_dir, should_auto_download
from src.constants import PROJECT_ROOT

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Satellite Land-Use Classifier API starting up...")
    if should_auto_download():
        models_dir = get_configured_models_dir()
        logger.info(f"Checking/downloading model checkpoints into {models_dir}...")
        ensure_models(models_dir=models_dir, allow_missing=True)

    service = ModelService.get_instance()
    loaded = service.preload_required_models()
    logger.info(
        f"Target compute device: {service.device} | "
        f"resnet18_loaded={loaded.get('resnet18', False)} | "
        f"custom_cnn_loaded={loaded.get('custom_cnn', False)}"
    )
    yield
    logger.info("Satellite Land-Use Classifier API shutting down.")


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    app = FastAPI(
        title="Satellite Land-Use Classifier API",
        description=(
            "Deep learning API for EuroSAT RGB land-use / land-cover classification. "
            "Supports Custom CNN baseline, fine-tuned ResNet-18 transfer learning, "
            "Grad-CAM visual explainability, and calibrated OOD detection."
        ),
        version="0.2.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    cors_origins = _parse_cors_origins()
    # Enable CORS for frontend integration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=(cors_origins != ["*"]),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register root routes
    app.include_router(health_router)
    app.include_router(predict_router)

    # Register /api prefixed routes for proxy compatibility
    app.include_router(health_router, prefix="/api")
    app.include_router(predict_router, prefix="/api")

    # Mount frontend static distribution if built
    frontend_dist = PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.exists() and (frontend_dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
        logger.info(f"Mounted frontend static files from: {frontend_dist}")

    return app


app = create_app()
