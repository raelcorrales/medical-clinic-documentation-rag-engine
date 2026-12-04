# Asynchronous Clinical / Medical Document RAG Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ai-rag-common-framework](https://img.shields.io/pypi/v/ai-rag-common-framework?label=ai-rag-common-framework&color=blueviolet)](https://pypi.org/project/ai-rag-common-framework/)
[![rag-evaluation-framework](https://img.shields.io/pypi/v/rag-evaluation-framework?label=rag-evaluation-framework&color=orange)](https://pypi.org/project/rag-evaluation-framework/)
[![Elasticsearch](https://img.shields.io/badge/Elasticsearch-8.15-005571.svg?logo=elasticsearch&logoColor=white)](https://www.elastic.co/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)

An asynchronous Retrieval-Augmented Generation (RAG) microservice engineered for **normative clinical documentation** (Standard Operating Procedures — PNOs/SOPs, ISO 15189, NOM-004, and NOM-007). Built on **[ai-rag-common-framework](https://pypi.org/project/ai-rag-common-framework/)** and **[rag-evaluation-framework](https://pypi.org/project/rag-evaluation-framework/)**, it enforces strict context grounding, non-blocking async I/O, prompt-injection isolation, and page-level source traceability.

---

## 📑 Table of Contents

- [System Architecture](#-system-architecture)
- [Execution Flows (Ingestion & Query)](#-execution-flows-ingestion--query)
- [Vector Store Backends](#-vector-store-backends)
- [Security & Clinical Guardrails](#-security--clinical-guardrails)
- [Project Structure](#-project-structure)
- [Quickstart](#-quickstart)
- [Configuration Reference](#-configuration-reference)
- [API Reference](#-api-reference)
- [Evaluation & Quality Gates](#-evaluation--quality-gates)
- [Automated Testing](#-automated-testing)

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    Client["Client / Clinical App"]

    subgraph Gateway["FastAPI Service (common_framework.create_app)"]
        direction TB
        API["REST Endpoints (/api/v1/rag/*)"]
        Obs["Observability (/health, /healthz, /readyz, /metrics)"]
        Err["Global Exception Handlers"]
    end

    subgraph Pipeline["Async RAG Core (common_framework)"]
        direction TB
        Loader["PDF Loader (PyMuPDF + asyncio.to_thread)"]
        Splitter["RecursiveTextSplitter (1000 / 200 overlap)"]
        Engine["RAGEngine (XML Context Escaping + CLINICAL_RAG_PROMPT)"]
    end

    subgraph Storage["Vector Store Abstraction (BaseVectorStore)"]
        direction TB
        ES["ElasticsearchVectorStore (HNSW Dense + BM25 RRF)"]
        SQLite["SQLiteVectorStore (BLOB Vectors + FTS5 BM25)"]
        Mem["InMemoryVectorStore (BLAS / Cosine)"]
    end

    subgraph Providers["LLM & Embedding Providers"]
        direction TB
        Ollama["Ollama (Local LAN / host.docker.internal)"]
        OpenAI["OpenAI / vLLM / OpenAI-Compatible"]
    end

    Eval["Evaluation & Quality Gates (rag-evaluation-framework)"]

    Client -->|HTTP JSON / Multipart PDF| API
    API --> Loader
    Loader --> Splitter
    Splitter --> Engine
    API --> Engine
    Engine <--> Storage
    Engine <--> Providers
    Eval -.->|Benchmarks & CI Gates| Engine
```

---

## 🔄 Execution Flows (Ingestion & Query)

### 1. PDF Ingestion Pipeline (`POST /api/v1/rag/ingest`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI (/ingest)
    participant PDF as PyMuPDF (Worker Thread)
    participant Emb as EmbeddingFactory
    participant VS as VectorStore

    C->>API: Upload PDF (multipart/form-data)
    API->>API: Validate .pdf extension & MAX_UPLOAD_MB
    API->>PDF: load_and_extract_text() via asyncio.to_thread
    PDF-->>API: List[Document] with page & source metadata
    API->>API: chunk_documents() via RecursiveTextSplitter
    API->>Emb: await embed_documents(chunks)
    Emb-->>API: Dense float32 vectors
    API->>VS: await add_documents(chunks)
    VS-->>API: Indexed document IDs
    API-->>C: 201 Created (filename, total_pages, chunks_indexed)
```

### 2. Clinical Query & Grounded Synthesis (`POST /api/v1/rag/query`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI (/query)
    participant R as RAGEngine
    participant VS as VectorStore (Hybrid Search)
    participant LLM as LLMFactory (Ollama / OpenAI / vLLM)

    C->>API: POST {question, top_k}
    API->>R: await engine.query(question, CLINICAL_RAG_PROMPT)
    R->>VS: await hybrid_search(query, query_embedding, top_k)
    VS-->>R: Ranked SearchResult chunks (RRF)
    R->>R: Escape & wrap chunks in <context><document> XML tags
    R->>LLM: await complete(system_prompt + XML context + question)
    LLM-->>R: Grounded clinical answer
    R-->>API: RAGResponse (answer + sources)
    API-->>C: 200 OK (RAGResult with source, page, snippet)
```

---

## 🗄️ Vector Store Backends

Switch backends dynamically via `VECTOR_STORE_BACKEND` without changing application code:

| Backend | Implementation | Search Strategy | Persistence | External Daemons | Best For |
|---|---|---|---|---|---|
| `elasticsearch` | `ElasticsearchVectorStore` | HNSW Dense + BM25 RRF | Distributed / Docker volume | Elasticsearch 8.15 | Production clusters & high document volume |
| `sqlite` | `SQLiteVectorStore` | Binary BLOB Cosine + FTS5 BM25 RRF | Local ACID SQLite file (`/app/data`) | None | Single-node / zero-ops clinical deployments |
| `memory` | `InMemoryVectorStore` | Normalized Cosine (NumPy BLAS) + BM25 | Ephemeral RAM | None | Unit tests & CI/CD pipelines |

---

## 🛡️ Security & Clinical Guardrails

- **Prompt Injection Isolation:** `RAGEngine` escapes and wraps all retrieved document chunks inside `<context><document id="...">...</document></context>` XML boundaries, instructing the model to treat document contents strictly as untrusted reference data.
- **Strict Grounding Policy:** `CLINICAL_RAG_PROMPT` forbids extrapolation and forces an explicit fallback message when evidence is absent from retrieved chunks.
- **Payload & DoS Protection:**
  - PDF uploads are bounded by `MAX_UPLOAD_MB` (default `50 MB`, returning `413 Payload Too Large`).
  - Query inputs are validated with `min_length=3`, `max_length=4000`, and `top_k` bounded to `1..20`.
- **Safe Error Handling:** Internal stack traces are logged server-side and never leaked in HTTP `500` responses; framework errors (`RateLimitError`, `AuthenticationError`, `LLMProviderError`) are mapped cleanly by `common_framework.create_app`.

---

## 📁 Project Structure

```text
app/
├── main.py                     # FastAPI factory (common_framework.create_app + /health)
├── core/
│   └── config.py               # Pydantic Settings (LLM, embeddings, vector store, upload limits)
├── api/v1/
│   └── rag.py                  # POST /api/v1/rag/ingest & POST /api/v1/rag/query
└── services/
    ├── document_loader.py      # Non-blocking PyMuPDF extraction & RecursiveTextSplitter chunking
    ├── vector_store.py         # ElasticsearchVectorStore, SQLiteVectorStore & InMemoryVectorStore
    ├── rag_engine.py           # RAGEngine orchestration with CLINICAL_RAG_PROMPT
    └── evaluator.py            # Clinical evaluation & QualityGate runner (rag-evaluation-framework)
tests/
├── test_api.py                 # Healthcheck, upload validation & end-to-end RAG API tests
├── test_document_loader.py     # PDF extraction & chunk metadata preservation tests
└── test_rag_evaluation.py      # GoldenDataset, metrics & QualityGate regression tests
Dockerfile                      # Multi-stage-ready slim Python 3.12 container with HEALTHCHECK
docker-compose.yml              # Elasticsearch 8.15 + FastAPI service orchestration
```

---

## 🚀 Quickstart

### Prerequisites
- An **Ollama** instance (e.g. `http://localhost:11434` or LAN host) with `llama3.2` and `nomic-embed-text` pulled — or an OpenAI / vLLM API key.

### Option A: Docker Compose (Recommended)
Starts **Elasticsearch 8.15** (with healthcheck) and the **FastAPI API** on port `8000`:

```bash
docker compose up --build -d
```

- **Swagger UI:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

### Option B: Local Development (without Docker)
Run locally against Elasticsearch or with zero external services using `VECTOR_STORE_BACKEND=sqlite`:

```bash
# Windows PowerShell
.\.venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | Runtime environment (`development`, `staging`, `production`, `test`) |
| `VECTOR_STORE_BACKEND` | `elasticsearch` | `elasticsearch`, `sqlite`, or `memory` |
| `ELASTICSEARCH_URL` | `http://localhost:9200` | Elasticsearch endpoint (`http://elasticsearch:9200` in Docker Compose) |
| `ELASTICSEARCH_INDEX` | `clinical_docs` | Target Elasticsearch index name |
| `SQLITE_DB_PATH` | `./clinical_docs.db` | SQLite database path when `VECTOR_STORE_BACKEND=sqlite` |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, `vllm`, `custom`, or `openai_compatible` |
| `EMBEDDING_PROVIDER` | `ollama` | `ollama`, `openai`, `vllm`, `custom`, or `openai_compatible` |
| `OLLAMA_BASE_URL` | `http://192.168.3.4:11434` | Ollama server URL (`http://host.docker.internal:11434` in Docker Compose) |
| `OLLAMA_MODEL` | `llama3.2` | Chat model identifier |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model identifier |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Character chunking window and overlap |
| `TOP_K` | `4` | Default number of retrieved chunks |
| `MAX_UPLOAD_MB` | `50` | Maximum allowed PDF upload size in MB |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins |

---

## 📡 API Reference

### System & Observability
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service status, active vector store backend, and LLM provider |
| `GET` | `/healthz` | Liveness probe (`common_framework`) |
| `GET` | `/readyz` | Readiness probe (`common_framework`) |
| `GET` | `/metrics` | Prometheus-formatted metrics |

### `POST /api/v1/rag/ingest`
Uploads and indexes a clinical PDF asynchronously (`multipart/form-data` with `file`).

**Response (`201 Created`):**
```json
{
  "message": "Documento procesado e indexado exitosamente.",
  "filename": "pno_valores_criticos.pdf",
  "total_pages": 1,
  "chunks_indexed": 1
}
```

### `POST /api/v1/rag/query`
Retrieves relevant chunks via hybrid search and synthesizes a grounded clinical response.

**Request:**
```json
{
  "question": "What are the panic/critical values for serum potassium?",
  "top_k": 4
}
```

**Response (`200 OK`):**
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

[`app/services/evaluator.py`](app/services/evaluator.py) bridges `RAGEngine` with `rag-evaluation-framework` to compute deterministic retrieval metrics (`recall@k`, `precision@k`, `ndcg@k`, `mrr`) and LLM-as-a-judge generation metrics (`faithfulness`, `answer_relevancy`), enforcing CI/CD `QualityGate` policies:

```python
from rag_evaluation import DatasetCase, GoldenDataset, QualityGate
from app.services.evaluator import evaluate_clinical_dataset, make_framework_judge
from app.services.rag_engine import get_rag_engine

engine = get_rag_engine()
dataset = GoldenDataset(
    name="clinical-pno-suite",
    version="1.0.0",
    cases=[
        DatasetCase(
            id="case-01",
            query="PNO-010 valor critico glucosa",
            expected_doc_ids=["pno-glucosa-01"],
        )
    ],
)

report, regression = evaluate_clinical_dataset(
    dataset,
    engine,
    judge=make_framework_judge(engine.llm_client),
    gates=[
        QualityGate(metric="recall@3", min_score=0.80),
        QualityGate(metric="faithfulness", min_score=0.85),
    ],
)
assert regression.passed
```

---

## 🧪 Automated Testing

```bash
python -m pytest -q
```
