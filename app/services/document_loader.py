import asyncio
from pathlib import Path
import pymupdf
from common_framework import Document, RecursiveTextSplitter
from app.core.config import get_settings


def _extract_pages_sync(file_path: Path) -> list[Document]:
    """Extrae sincrónicamente texto y metadatos de un archivo PDF usando PyMuPDF."""
    if not file_path.exists():
        raise FileNotFoundError(f"Documento no encontrado: {file_path}")

    documents: list[Document] = []
    with pymupdf.open(file_path) as pdf_doc:
        total_pages = len(pdf_doc)
        for page_num in range(total_pages):
            text = pdf_doc[page_num].get_text("text").strip()
            if text:
                documents.append(
                    Document(
                        content=text,
                        metadata={
                            "source": file_path.name,
                            "file_path": str(file_path.resolve()),
                            "page": page_num + 1,
                            "total_pages": total_pages,
                        },
                    )
                )
    return documents


async def load_and_extract_text(file_path: str | Path) -> list[Document]:
    """Carga y extrae texto de un PDF de forma asíncrona sin bloquear el event loop."""
    return await asyncio.to_thread(_extract_pages_sync, Path(file_path))


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Divide documentos en chunks preservando el contexto clínico y metadatos."""
    settings = get_settings()
    splitter = RecursiveTextSplitter(
        chunk_size=chunk_size or settings.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
