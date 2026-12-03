import json
from unittest.mock import AsyncMock

from common_framework import (
    ChatResponse,
    Document,
    InMemoryVectorStore,
    MockEmbeddingProvider,
    RAGEngine,
)
from rag_evaluation import (
    CallableJudge,
    DatasetCase,
    GoldenDataset,
    QualityGate,
)
from app.services.evaluator import evaluate_clinical_dataset, make_framework_judge


def _build_clinical_engine() -> tuple[RAGEngine, list[Document]]:
    docs = [
        Document(
            id="pno-glucosa-01",
            content="PNO-010: El valor critico de glucosa es < 45 mg/dL o > 450 mg/dL. Notificar al medico en menos de 15 minutos.",
            metadata={"doc_id": "pno-glucosa-01", "source": "PNO-010.pdf", "page": 1},
        ),
        Document(
            id="pno-calibracion-02",
            content="PNO-002: La calibracion del espectrofotometro se realiza diariamente antes de procesar muestras clinicas.",
            metadata={"doc_id": "pno-calibracion-02", "source": "PNO-002.pdf", "page": 2},
        ),
        Document(
            id="iso-bioseguridad-03",
            content="ISO 15189: Todo derrame biologico debe contenerse con hipoclorito de sodio al 0.5% y registrarse en la bitacora.",
            metadata={"doc_id": "iso-bioseguridad-03", "source": "ISO-15189.pdf", "page": 4},
        ),
    ]

    mock_llm = AsyncMock()
    mock_llm.complete = AsyncMock(
        return_value=ChatResponse(
            content="Notificar al medico en menos de 15 minutos si la glucosa es < 45 mg/dL o > 450 mg/dL.",
            model="mock-clinical-llm",
        )
    )

    engine = RAGEngine(
        vector_store=InMemoryVectorStore(),
        embedding_provider=MockEmbeddingProvider(dimension=64),
        llm_client=mock_llm,
    )
    engine.ingest_documents_sync(docs)
    return engine, docs


def test_clinical_rag_evaluation_and_quality_gates():
    engine, _ = _build_clinical_engine()

    dataset = GoldenDataset(
        name="clinical-pno-smoke",
        version="1.0.0",
        cases=[
            DatasetCase(
                id="case-glucosa",
                query="PNO-010 valor critico glucosa < 45 mg/dL",
                expected_doc_ids=["pno-glucosa-01"],
            ),
            DatasetCase(
                id="case-bioseguridad",
                query="ISO 15189 derrame biologico hipoclorito de sodio",
                expected_doc_ids=["iso-bioseguridad-03"],
            ),
        ],
    )

    def _mock_judge_fn(prompt: str) -> str:
        return json.dumps({"score": 0.95, "reason": "Grounded in clinical PNO context."})

    gates = [
        QualityGate(metric="recall@3", min_score=0.5),
        QualityGate(metric="faithfulness", min_score=0.8),
        QualityGate(metric="answer_relevancy", min_score=0.8),
    ]

    report, regression = evaluate_clinical_dataset(
        dataset,
        engine,
        top_k=3,
        k_values=(1, 3),
        judge=CallableJudge(_mock_judge_fn),
        gates=gates,
    )

    assert report.dataset_name == "clinical-pno-smoke"
    assert len(report.cases) == 2
    assert report.summary["recall@3"] >= 0.5
    assert report.summary["faithfulness"] == 0.95
    assert report.metadata["avg_latency_ms"] >= 0.0
    assert regression is not None
    assert regression.passed is True


def test_make_framework_judge_wraps_async_llm_client():
    mock_llm = AsyncMock()
    mock_llm.complete = AsyncMock(
        return_value=ChatResponse(
            content='{"score": 0.9, "reason": "Verified"}',
            model="mock-judge",
        )
    )
    judge = make_framework_judge(mock_llm, model="mock-judge")
    output = judge.complete("Evaluate faithfulness")
    assert '"score": 0.9' in output
