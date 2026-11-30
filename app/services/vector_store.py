from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from common_framework import (
    BaseVectorStore,
    Document,
    InMemoryVectorStore,
    SQLiteVectorStore,
    SearchResult,
    reciprocal_rank_fusion,
)
from app.core.config import get_settings


class ElasticsearchVectorStore(BaseVectorStore):
    """Adaptador asíncrono ligero de Elasticsearch sobre BaseVectorStore (sin LangChain)."""

    def __init__(
        self,
        es_url: str,
        default_index: str = "clinical_docs",
        api_key: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        verify_certs: bool = True,
    ) -> None:
        try:
            from elasticsearch import AsyncElasticsearch
        except ImportError as exc:
            raise ImportError(
                "Se requiere 'elasticsearch>=8.15.0' para usar VECTOR_STORE_BACKEND=elasticsearch."
            ) from exc

        client_kwargs: dict[str, Any] = {"hosts": [es_url], "verify_certs": verify_certs}
        if api_key:
            client_kwargs["api_key"] = api_key
        elif username and password:
            client_kwargs["basic_auth"] = (username, password)

        self._client = AsyncElasticsearch(**client_kwargs)
        self._default_index = default_index

    def _index_name(self, collection: str) -> str:
        return self._default_index if collection == "default" else f"{self._default_index}_{collection}"

    async def _ensure_index(self, index_name: str, dims: int) -> None:
        if await self._client.indices.exists(index=index_name):
            return
        await self._client.indices.create(
            index=index_name,
            mappings={
                "properties": {
                    "content": {"type": "text"},
                    "metadata": {"type": "object", "enabled": True},
                    "embedding": {"type": "dense_vector", "dims": dims, "index": True, "similarity": "cosine"},
                }
            },
        )

    async def add_documents(self, documents: list[Document], collection: str = "default") -> list[str]:
        if not documents:
            return []
        first_emb = documents[0].embedding
        if not first_emb:
            raise ValueError("Los documentos deben incluir embeddings antes de indexarse.")

        index_name = self._index_name(collection)
        await self._ensure_index(index_name, len(first_emb))

        operations: list[dict[str, Any]] = []
        ids: list[str] = []
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"El documento {doc.id!r} no tiene embedding.")
            operations.append({"index": {"_index": index_name, "_id": doc.id}})
            operations.append({"content": doc.content, "metadata": doc.metadata, "embedding": doc.embedding})
            ids.append(doc.id)

        await self._client.bulk(operations=operations, refresh="wait_for")
        return ids

    @staticmethod
    def _build_filter(filter_metadata: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
        if not filter_metadata:
            return []
        return [{"term": {f"metadata.{k}.keyword" if isinstance(v, str) else f"metadata.{k}": v}} for k, v in filter_metadata.items()]

    @staticmethod
    def _hits_to_results(hits: list[dict[str, Any]], collection: str, normalize: bool = False) -> list[SearchResult]:
        """Convierte hits de ES a SearchResult (score validado en [0, 1]).

        El _score de kNN coseno ya está en [0, 1]; el de BM25 no tiene tope, por lo que
        con normalize=True se divide por el máximo de los hits.
        """
        raw = [float(hit.get("_score") or 0.0) for hit in hits]
        top = max(raw, default=0.0)
        results: list[SearchResult] = []
        for hit, score in zip(hits, raw):
            if normalize:
                score = score / top if top > 0 else 0.0
            src = hit.get("_source", {})
            doc = Document(id=hit["_id"], content=src.get("content", ""), metadata=src.get("metadata", {}))
            results.append(SearchResult(document=doc, score=min(max(score, 0.0), 1.0), collection=collection))
        return results

    async def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        collection: str = "default",
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        index_name = self._index_name(collection)
        if not await self._client.indices.exists(index=index_name):
            return []
        knn_query: dict[str, Any] = {
            "field": "embedding",
            "query_vector": query_embedding,
            "k": top_k,
            "num_candidates": max(top_k * 4, 20),
        }
        filters = self._build_filter(filter_metadata)
        if filters:
            knn_query["filter"] = filters
        resp = await self._client.search(index=index_name, knn=knn_query, size=top_k, _source=["content", "metadata"])
        return self._hits_to_results(resp.get("hits", {}).get("hits", []), collection)

    async def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 4,
        collection: str = "default",
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        index_name = self._index_name(collection)
        if not await self._client.indices.exists(index=index_name):
            return []
        dense_results = await self.similarity_search(query_embedding, top_k=top_k * 2, collection=collection, filter_metadata=filter_metadata)
        bm25_query: dict[str, Any] = {"bool": {"must": [{"match": {"content": query_text}}]}}
        filters = self._build_filter(filter_metadata)
        if filters:
            bm25_query["bool"]["filter"] = filters
        resp = await self._client.search(index=index_name, query=bm25_query, size=top_k * 2, _source=["content", "metadata"])
        sparse_results = self._hits_to_results(resp.get("hits", {}).get("hits", []), collection, normalize=True)
        return reciprocal_rank_fusion(dense_results, sparse_results, dense_weight=dense_weight, sparse_weight=sparse_weight, top_k=top_k)

    async def delete(self, document_ids: list[str], collection: str = "default") -> None:
        if not document_ids:
            return
        index_name = self._index_name(collection)
        ops = [{"delete": {"_index": index_name, "_id": doc_id}} for doc_id in document_ids]
        await self._client.bulk(operations=ops, refresh="wait_for")

    async def delete_collection(self, collection: str) -> None:
        index_name = self._index_name(collection)
        if await self._client.indices.exists(index=index_name):
            await self._client.indices.delete(index=index_name)

    async def list_collections(self) -> list[str]:
        indices = await self._client.indices.get(index=f"{self._default_index}*")
        return list(indices.keys())

    async def count(self, collection: Optional[str] = None) -> int:
        target = self._index_name(collection) if collection else f"{self._default_index}*"
        resp = await self._client.count(index=target)
        return int(resp.get("count", 0))


@lru_cache(maxsize=1)
def get_vector_store() -> BaseVectorStore:
    """Instancia y retorna el VectorStore configurado (Elasticsearch, SQLite o memoria)."""
    settings = get_settings()
    if settings.VECTOR_STORE_BACKEND == "elasticsearch":
        return ElasticsearchVectorStore(
            es_url=settings.ELASTICSEARCH_URL,
            default_index=settings.ELASTICSEARCH_INDEX,
            api_key=settings.ELASTICSEARCH_API_KEY,
            username=settings.ELASTICSEARCH_USERNAME,
            password=settings.ELASTICSEARCH_PASSWORD,
            verify_certs=settings.ELASTICSEARCH_SSL_VERIFY,
        )
    if settings.VECTOR_STORE_BACKEND == "sqlite":
        return SQLiteVectorStore(db_path=settings.SQLITE_DB_PATH)
    if settings.VECTOR_STORE_BACKEND == "memory":
        return InMemoryVectorStore()
    raise ValueError(f"Backend vectorial no soportado: {settings.VECTOR_STORE_BACKEND}")
