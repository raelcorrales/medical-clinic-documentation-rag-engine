"""Clinical RAG evaluation & quality gate service powered by rag-evaluation-framework."""

from __future__ import annotations

import time
from typing import Optional, Sequence

from common_framework import BaseLLMClient, ChatMessage, RAGEngine, Role
from common_framework.core._async import run_sync
from rag_evaluation import (
    CallableJudge,
    DatasetCase,
    EvaluationReport,
    Evaluator,
    GoldenDataset,
    LLMJudge,
    QualityGate,
    RAGResponse as EvalRAGResponse,
    RegressionReport,
    evaluate_gates,
)


def make_framework_judge(
    llm_client: BaseLLMClient,
    model: Optional[str] = None,
) -> CallableJudge:
    """Adapt an async common_framework BaseLLMClient to rag_evaluation's LLMJudge protocol."""

    def _complete(prompt: str) -> str:
        resp = run_sync(
            llm_client.complete(
                messages=[ChatMessage(role=Role.USER, content=prompt)],
                model=model,
                temperature=0.0,
            )
        )
        return resp.content

    return CallableJudge(_complete)


def evaluate_clinical_dataset(
    dataset: GoldenDataset,
    engine: RAGEngine,
    *,
    top_k: int = 4,
    collection: str = "default",
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    judge: Optional[LLMJudge] = None,
    k_values: Sequence[int] = (1, 3, 4),
    gates: Optional[Sequence[QualityGate]] = None,
    baseline: Optional[EvaluationReport] = None,
) -> tuple[EvaluationReport, Optional[RegressionReport]]:
    """Run retrieval/generation evaluation on a GoldenDataset against RAGEngine."""

    def _run_case(case: DatasetCase) -> EvalRAGResponse:
        start = time.perf_counter()
        rag_res = run_sync(
            engine.query(
                query=case.query,
                top_k=top_k,
                collection=collection,
                system_prompt=system_prompt,
                model=model,
                temperature=0.0,
            )
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        return EvalRAGResponse(
            case_id=case.id,
            retrieved_doc_ids=[
                str(r.document.metadata.get("parent_id") or r.document.metadata.get("doc_id") or r.document.id)
                for r in rag_res.sources
            ],
            contexts=[r.document.content for r in rag_res.sources],
            answer=rag_res.answer,
            latency_ms=round(latency_ms, 3),
        )

    evaluator = Evaluator(k_values=k_values, judge=judge)
    report = evaluator.evaluate(dataset, _run_case)
    regression = evaluate_gates(report, gates, baseline=baseline) if gates else None
    return report, regression
