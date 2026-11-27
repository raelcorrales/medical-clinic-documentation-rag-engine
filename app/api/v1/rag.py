import logging
import tempfile
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.document_loader import chunk_documents, load_and_extract_text
from app.services.rag_engine import RAGResult, generate_rag_response, get_rag_engine

logger = logging.getLogger("medical_rag.api")
router = APIRouter(prefix="/rag", tags=["RAG Medical Engine"])


class IngestResponse(BaseModel):
    message: str
    filename: str
    total_pages: int
    chunks_indexed: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000, description="Pregunta clínica o consulta sobre PNO/ISO")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Cantidad de fragmentos a recuperar")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Subir e indexar un documento clínico en PDF",
)
async def ingest_document(file: UploadFile = File(...)):
    """Recibe un archivo PDF clínico (PNO, norma, guía), extrae su texto, divide en chunks

    e indexa sus embeddings de forma asíncrona en el VectorStore configurado.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Solo se admiten archivos en formato PDF.",
        )

    max_bytes = get_settings().MAX_UPLOAD_MB * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"El archivo excede el tamaño máximo permitido ({get_settings().MAX_UPLOAD_MB} MB).",
        )

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_path = Path(tmp_file.name)
        tmp_file.write(raw_bytes)

    try:
        documents = await load_and_extract_text(tmp_path)
        if not documents:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="El PDF no contiene texto extraíble.",
            )

        for doc in documents:
            doc.metadata["source"] = file.filename
            doc.metadata["file_path"] = file.filename

        chunks = chunk_documents(documents)
        engine = get_rag_engine()
        embeddings = await engine.embedding_provider.embed_documents([c.content for c in chunks])
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        added_ids = await engine.vector_store.add_documents(chunks)

        total_pages = int(documents[-1].metadata.get("total_pages", len(documents)))
        return IngestResponse(
            message="Documento procesado e indexado exitosamente.",
            filename=file.filename,
            total_pages=total_pages,
            chunks_indexed=len(added_ids),
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


@router.post(
    "/query",
    response_model=RAGResult,
    status_code=status.HTTP_200_OK,
    summary="Consultar el motor RAG sobre la documentación clínica",
)
async def query_rag(request: QueryRequest):
    """Consulta la base documental médica mediante recuperación vectorial y generación con LLM."""
    try:
        return await generate_rag_response(question=request.question, top_k=request.top_k)
    except Exception:
        logger.exception("Error procesando consulta RAG")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno al procesar la consulta RAG.",
        )
