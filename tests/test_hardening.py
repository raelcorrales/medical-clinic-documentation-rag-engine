from unittest.mock import AsyncMock, patch

import pytest
from common_framework import (
    ChatResponse,
    Document,
    InMemoryVectorStore,
    MockEmbeddingProvider,
    RAGEngine,
    SQLiteVectorStore,
)
from fastapi import HTTPException

from app.core.config import get_settings
from app.core.security import require_api_key, safe_filename
from app.services import rag_engine as svc
from app.services.privacy import redact_query
from app.services.vector_store import ElasticsearchVectorStore


def _engine(store, answer="Respuesta con base en el PNO."):
    llm = AsyncMock()
    llm.complete = AsyncMock(return_value=ChatResponse(content=answer, model="m"))
    return RAGEngine(vector_store=store, embedding_provider=MockEmbeddingProvider(dimension=64), llm_client=llm), llm


def _chunks():
    return [Document(content="Valor critico de glucosa menor a 45 mg/dL.", metadata={"source": "pno.pdf", "page": 1})]


# --- ES: el score BM25 sin tope debe normalizarse a [0, 1] (antes: ValidationError) ---
def test_es_bm25_scores_are_normalized():
    hits = [
        {"_id": "a", "_score": 12.7, "_source": {"content": "x", "metadata": {}}},
        {"_id": "b", "_score": 6.35, "_source": {"content": "y", "metadata": {}}},
    ]
    res = ElasticsearchVectorStore._hits_to_results(hits, "c", normalize=True)
    assert [r.score for r in res] == [1.0, 0.5]


def test_es_dense_scores_are_clamped():
    hits = [{"_id": "a", "_score": 1.0000001, "_source": {"content": "x"}}]
    assert ElasticsearchVectorStore._hits_to_results(hits, "c")[0].score == 1.0


# --- Sin evidencia: no se llama al LLM ---
async def test_no_evidence_skips_llm():
    engine, llm = _engine(InMemoryVectorStore())
    with patch.object(svc, "get_rag_engine", return_value=engine), patch.object(
        svc, "_build_llm_client", return_value=(llm, "m", 0.0)
    ):
        res = await svc.generate_rag_response("¿Qué hacer con glucosa crítica?")
    assert res.answer == svc.NOT_FOUND_MESSAGE and res.sources == []
    llm.complete.assert_not_called()


async def test_min_score_filters_weak_evidence(monkeypatch):
    engine, llm = _engine(InMemoryVectorStore())
    monkeypatch.setattr(get_settings(), "MIN_SCORE", 0.99999)
    with patch.object(svc, "get_rag_engine", return_value=engine), patch.object(
        svc, "_build_llm_client", return_value=(llm, "m", 0.0)
    ):
        await svc.index_chunks(_chunks())
        res = await svc.generate_rag_response("tema totalmente distinto zzz")
    assert res.sources == []
    llm.complete.assert_not_called()


async def test_llm_not_found_answer_drops_sources():
    engine, llm = _engine(InMemoryVectorStore(), answer=svc.NOT_FOUND_MESSAGE)
    with patch.object(svc, "get_rag_engine", return_value=engine), patch.object(
        svc, "_build_llm_client", return_value=(llm, "m", 0.0)
    ):
        await svc.index_chunks(_chunks())
        res = await svc.generate_rag_response("glucosa critica")
    assert res.answer == svc.NOT_FOUND_MESSAGE and res.sources == []


# --- Embeddings: colección por modelo, y reingesta idempotente ---
def test_collection_changes_with_embedding_model(monkeypatch):
    a = svc.active_collection()
    monkeypatch.setattr(get_settings(), "OLLAMA_EMBED_MODEL", "otro-modelo:latest")
    assert svc.active_collection() != a
    assert svc.active_collection().replace("_", "").replace("-", "").isalnum()


async def test_model_change_yields_no_evidence_instead_of_garbage(monkeypatch):
    engine, llm = _engine(InMemoryVectorStore())
    with patch.object(svc, "get_rag_engine", return_value=engine), patch.object(
        svc, "_build_llm_client", return_value=(llm, "m", 0.0)
    ):
        await svc.index_chunks(_chunks())
        monkeypatch.setattr(get_settings(), "OLLAMA_EMBED_MODEL", "otro-modelo")
        res = await svc.generate_rag_response("glucosa critica")
    assert res.sources == []
    llm.complete.assert_not_called()


@pytest.mark.parametrize("make_store", [InMemoryVectorStore, lambda: SQLiteVectorStore(db_path=":memory:")])
async def test_reingest_does_not_duplicate(make_store):
    engine, _ = _engine(make_store())
    with patch.object(svc, "get_rag_engine", return_value=engine):
        await svc.index_chunks(_chunks())
        await svc.index_chunks(_chunks())
    assert await engine.vector_store.count(svc.active_collection()) == 1


# --- Privacidad ---
def test_redact_query_masks_pii():
    out = redact_query("Paciente juan@mail.com, CURP PEPJ800101HDFRRN09, tel 555-123-4567, expediente: AB12345")
    assert "juan@mail.com" not in out
    assert "PEPJ800101HDFRRN09" not in out
    assert "AB12345" not in out


async def test_query_is_redacted_before_llm():
    engine, llm = _engine(InMemoryVectorStore())
    with patch.object(svc, "get_rag_engine", return_value=engine), patch.object(
        svc, "_build_llm_client", return_value=(llm, "m", 0.0)
    ):
        await svc.index_chunks(_chunks())
        res = await svc.generate_rag_response("glucosa critica de juan@mail.com")
    sent = llm.complete.call_args.kwargs["messages"][1].content
    assert "juan@mail.com" not in sent and "juan@mail.com" not in res.query


# --- Autenticación / nombres de archivo ---
async def test_api_key_enforced(monkeypatch):
    monkeypatch.setattr(get_settings(), "API_KEY", "secreto")
    with pytest.raises(HTTPException) as e:
        await require_api_key(None)
    assert e.value.status_code == 401
    with pytest.raises(HTTPException):
        await require_api_key("incorrecta")
    assert await require_api_key("secreto") is None


async def test_production_without_api_key_fails_closed(monkeypatch):
    monkeypatch.setattr(get_settings(), "API_KEY", None)
    monkeypatch.setattr(get_settings(), "APP_ENV", "production")
    with pytest.raises(HTTPException) as e:
        await require_api_key(None)
    assert e.value.status_code == 503


def test_safe_filename():
    assert safe_filename("../../etc/pas\nswd<>.pdf") == "pas_swd__.pdf"
    assert safe_filename("C:\\x\\PNO 001.pdf") == "PNO 001.pdf"


async def test_ingest_rejects_fake_pdf_and_requires_key(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/api/v1/rag/ingest", files={"file": ("a.pdf", b"no soy pdf", "application/pdf")})
        assert r.status_code == 400
        monkeypatch.setattr(get_settings(), "API_KEY", "k")
        r = await c.post("/api/v1/rag/query", json={"question": "hola mundo"})
        assert r.status_code == 401
