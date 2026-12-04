# Asynchronous Clinical / Medical Document RAG Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ai-rag-common-framework](https://img.shields.io/pypi/v/ai-rag-common-framework?label=ai-rag-common-framework&color=blueviolet)](https://pypi.org/project/ai-rag-common-framework/)
[![rag-evaluation-framework](https://img.shields.io/pypi/v/rag-evaluation-framework?label=rag-evaluation-framework&color=orange)](https://pypi.org/project/rag-evaluation-framework/)
[![Elasticsearch](https://img.shields.io/badge/Elasticsearch-8.15-005571.svg?logo=elasticsearch&logoColor=white)](https://www.elastic.co/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)

An asynchronous Retrieval-Augmented Generation (RAG) microservice for querying normative clinical documentation (Standard Operating Procedures — PNOs/SOPs, ISO 15189, and NOM guidelines), built on **[ai-rag-common-framework](https://pypi.org/project/ai-rag-common-framework/)** and **[rag-evaluation-framework](https://pypi.org/project/rag-evaluation-framework/)** with strict context grounding and source traceability.

---

## 🛠️ Tech Stack

- **RAG & API Foundation:** [ai-rag-common-framework](https://pypi.org/project/ai-rag-common-framework/) (`RAGEngine`, `LLMFactory`, `EmbeddingFactory`, `RecursiveTextSplitter`, `SQLiteVectorStore`, `InMemoryVectorStore`, FastAPI `create_app`)
- **Web Framework:** [FastAPI](https://fastapi.tiangolo.com/) (fully asynchronous, with `/health`, `/healthz`, `/readyz`, `/metrics`, and Swagger `/docs`)
- **Vector Stores:**
  - `elasticsearch` — [Elasticsearch 8.15](https://www.elastic.co/) (async HNSW dense + BM25 hybrid search via `ElasticsearchVectorStore`)
  - `sqlite` — Embedded `SQLiteVectorStore` with FTS5 BM25 hybrid search (zero external daemons)
  - `memory` — `InMemoryVectorStore` (testing / ephemeral runs)
- **LLM & Embeddings:** [Ollama](https://ollama.com/) (`llama3.2` + `nomic-embed-text`), OpenAI, vLLM, or any OpenAI-compatible endpoint
- **PDF Processing:** [PyMuPDF](https://pymupdf.readthedocs.io/) (`pymupdf`)
- **Evaluation & Quality Gates:** [rag-evaluation-framework](https://pypi.org/project/rag-evaluation-framework/) (`GoldenDataset`, `Evaluator`, `QualityGate`, `evaluate_gates`)
- **Testing:** [pytest](https://docs.pytest.org/) + `pytest-asyncio`

---

## 📁 Project Structure

```text
app/
├── main.py                     # FastAPI app factory (common_framework.create_app + /health)
├── core/
│   └── config.py               # Pydantic Settings (LLM, embeddings, vector store, upload limits)
├── api/v1/
│   └── rag.py                  # POST /api/v1/rag/ingest & POST /api/v1/rag/query
└── services/
    ├── document_loader.py      # Async PyMuPDF extraction & RecursiveTextSplitter chunking
    ├── vector_store.py         # ElasticsearchVectorStore, SQLiteVectorStore & InMemoryVectorStore
    ├── rag_engine.py           # RAGEngine orchestration with CLINICAL_RAG_PROMPT
    └── evaluator.py            # Clinical evaluation & QualityGate runner (rag-evaluation-framework)
tests/
├── test_api.py                 # Healthcheck, upload validation & end-to-end RAG API tests
├── test_document_loader.py     # PDF extraction & chunk metadata preservation tests
└── test_rag_evaluation.py      # GoldenDataset, metrics & QualityGate regression tests
```

---

## 🚀 Quickstart

### Prerequisites
- An Ollama server (e.g. `http://localhost:11434` or LAN host) with `llama3.2` and `nomic-embed-text` pulled — or an OpenAI / vLLM API key.

### Option A: Docker Compose (Recommended)
Starts both **Elasticsearch 8.15** and the **FastAPI service** on port `8000`:

```bash
docker compose up --build -d
```

- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`
- Prometheus metrics: `http://localhost:8000/metrics`

### Option B: Local Development (without Docker)
You can run locally against Elasticsearch or with zero external daemons using `VECTOR_STORE_BACKEND=sqlite`:

```bash
# On Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt

# Optional: copy and edit environment variables
cp .env.example .env

uvicorn app.main:app --reload --port 8000
```

---

## ⚙️ Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VECTOR_STORE_BACKEND` | `elasticsearch` | `elasticsearch`, `sqlite`, or `memory` |
| `ELASTICSEARCH_URL` | `http://localhost:9200` | Elasticsearch URL (auto-set to `http://elasticsearch:9200` in Docker Compose) |
| `SQLITE_DB_PATH` | `./clinical_docs.db` | SQLite database path when `VECTOR_STORE_BACKEND=sqlite` |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, `vllm`, `custom`, or `openai_compatible` |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama`, `openai`, `vllm`, `custom`, or `openai_compatible` |
| `OLLAMA_BASE_URL` | `http://192.168.3.4:11434` | Ollama base URL (`http://host.docker.internal:11434` in Docker Compose) |
| `MAX_UPLOAD_MB` | `50` | Maximum PDF upload size in MB |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins |

---

## 📡 API Endpoints

### System & Observability
- `GET /health` — Service health status (`status`, `app`, `vector_store`, `llm_provider`)
- `GET /healthz` / `GET /readyz` — Liveness & readiness probes
- `GET /metrics` — Prometheus metrics

### PDF Document Ingestion
- **Route:** `POST /api/v1/rag/ingest`
- **Body:** `multipart/form-data` with `file` (`.pdf`, max `MAX_UPLOAD_MB`)
- **Response (`201 Created`):**
```json
{
  "message": "Documento procesado e indexado exitosamente.",
  "filename": "pno_valores_criticos.pdf",
  "total_pages": 1,
  "chunks_indexed": 1
}
```

### Clinical RAG Query
- **Route:** `POST /api/v1/rag/query`
- **Body:** `question` (3–4000 chars), `top_k` (optional, 1–20)
```json
{
  "question": "What are the panic/critical values for serum potassium?",
  "top_k": 4
}
```
- **Response (`200 OK`):**
```json
{
  "query": "What are the panic/critical values for serum potassium?",
  "answer": "According to the provided clinical context, the panic values for serum potassium are: Below 2.8 mEq/L or Above 6.2 mEq/L (immediate risk of fatal arrhythmia).",
  "sources": [
    {
      "source": "pno_valores_criticos.pdf",
      "page": 1,
      "snippet": "HOSPITAL CENTRAL - LABORATORIO CLINICO\nPNO-LAB-014: Notificación de Valores Críticos..."
    }
  ]
}
```

---

## 📊 Evaluation & Quality Gates

[`app/services/evaluator.py`](app/services/evaluator.py) integrates `rag-evaluation-framework` to benchmark retrieval (`recall@k`, `precision@k`, `ndcg@k`, `mrr`) and generation (`faithfulness`, `answer_relevancy`) against `RAGEngine`, enforcing `QualityGate` thresholds via `evaluate_clinical_dataset()` and `make_framework_judge()`.

---

## 🧪 Automated Testing

```bash
python -m pytest -q
```
