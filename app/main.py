import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.ai_pipeline.model_registry import model_registry
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.database import check_db_connection
from app.services.storage_service import storage_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage_service.ensure_dirs()
    if settings.AI_LOAD_ON_STARTUP:
        logger.info("Preloading AI models at startup...")
        model_registry.preload_all()
    else:
        logger.info("AI models set to lazy load on first request (AI_LOAD_ON_STARTUP=false).")
    yield
    logger.info("Shutting down CivicEye AI backend.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Multimodal AI backend for CivicEye AI supporting Image, Video, Voice, and Text "
        "civic issue reporting, explainable severity scoring, duplicate clustering, "
        "department routing, and resolution verification."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded & annotated evidence files safely
storage_service.ensure_dirs()
app.mount("/media", StaticFiles(directory=str(storage_service.base_dir)), name="media")

app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["Health"])
def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "api_prefix": settings.API_V1_PREFIX,
    }


@app.get("/health", tags=["Health"])
def health():
    db_ok = check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "database_connected": db_ok,
        "ai_engines": model_registry.status_report(),
    }
