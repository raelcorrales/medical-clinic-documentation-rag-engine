import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from common_framework import Settings as FrameworkSettings, create_app as create_framework_app
from app.api.v1.rag import router as rag_router
from app.core.config import get_settings


logger = logging.getLogger("medical_rag.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.APP_ENV == "production" and not settings.API_KEY:
        raise RuntimeError("API_KEY es obligatoria cuando APP_ENV=production.")
    logger.info("Iniciando %s en modo %s", settings.APP_NAME, settings.APP_ENV)
    logger.info("Vector Store: %s | LLM: %s | Embeddings: %s", settings.VECTOR_STORE_BACKEND, settings.LLM_PROVIDER, settings.EMBEDDING_PROVIDER)
    yield
    logger.info("Deteniendo servicios...")


def create_app() -> FastAPI:
    settings = get_settings()
    fw_env = settings.APP_ENV if settings.APP_ENV in ("development", "staging", "production", "test") else "development"

    app = create_framework_app(
        title=settings.APP_NAME,
        version="1.0.0",
        description="Motor RAG Asíncrono para Documentación Clínica Normativa (PNOs, ISO 15189, NOMs)",
        cors_origins=settings.CORS_ORIGINS,
        include_metrics=True,
        settings=FrameworkSettings(framework_env=fw_env),
        lifespan=lifespan,
    )

    @app.get("/health", tags=["Health"])
    async def health_check():
        return {
            "status": "healthy",
            "app": settings.APP_NAME,
        }

    app.include_router(rag_router, prefix="/api/v1")
    return app


app = create_app()
