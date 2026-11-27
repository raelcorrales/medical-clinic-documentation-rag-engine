from contextlib import asynccontextmanager
from fastapi import FastAPI
from common_framework import Settings as FrameworkSettings, create_app as create_framework_app
from app.api.v1.rag import router as rag_router
from app.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    print(f"🚀 Iniciando {settings.APP_NAME} en modo {settings.APP_ENV}")
    print(f"📡 Vector Store: {settings.VECTOR_STORE_BACKEND} ({settings.ELASTICSEARCH_URL})")
    print(f"🧠 LLM: {settings.LLM_PROVIDER} ({settings.OLLAMA_BASE_URL} - {settings.OLLAMA_MODEL})")
    yield
    print("🛑 Deteniendo servicios...")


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
            "vector_store": settings.VECTOR_STORE_BACKEND,
            "llm_provider": settings.LLM_PROVIDER,
        }

    app.include_router(rag_router, prefix="/api/v1")
    return app


app = create_app()
