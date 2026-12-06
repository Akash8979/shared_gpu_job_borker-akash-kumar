"""Search past failures, answer from them, and evaluate both (app/retrieval does the work)."""

from __future__ import annotations

from app import settings
from app.models.retrieval import AnswerResponse, ResolutionOption, SearchHit, SearchRequest, SearchResponse
from app.retrieval.evaluator import build_evaluation_report
from app.retrieval.generator import build_grounded_answer
from app.retrieval.ingestion import load_failure_records
from app.retrieval.retriever import FailureRetriever, SearchResult, configured_retrieval_weights

# build_evaluation_report is re-exported: GET /retrieval/evaluate needs nothing around it.
__all__ = ["answer_from_failures", "build_evaluation_report", "build_failure_retriever", "search_failures"]

_NO_RESOLUTION_NOTE = "No resolution was recorded for this failure."


def build_failure_retriever() -> FailureRetriever:
    """The index over data/01b_failure_logs.jsonl with the configured strategy."""
    return FailureRetriever(load_failure_records(settings.FAILURE_LOGS_PATH).records, configured_retrieval_weights())


def build_search_hit(result: SearchResult) -> SearchHit:
    return SearchHit(**vars(result), note=None if result.resolution_recorded else _NO_RESOLUTION_NOTE)


def search_failures(retriever: FailureRetriever, payload: SearchRequest) -> SearchResponse:
    results = retriever.search(payload.query or payload.log, min(payload.top_k, settings.RETRIEVAL_MAX_TOP_K))
    return SearchResponse(
        strategy=settings.RETRIEVAL_STRATEGY,
        weights=retriever.weights,
        low_confidence=results[0].score < settings.RETRIEVAL_LOW_CONFIDENCE_SCORE,
        results=[build_search_hit(result) for result in results],
    )


def answer_from_failures(retriever: FailureRetriever, payload: SearchRequest) -> AnswerResponse:
    answer = build_grounded_answer(retriever, payload.query or payload.log, min(payload.top_k, settings.RETRIEVAL_MAX_TOP_K))
    return AnswerResponse(
        status=answer.status,
        answer=answer.answer,
        recommended_resolution=answer.recommended_resolution,
        confidence=answer.confidence,
        ambiguous=answer.ambiguous,
        candidates=[ResolutionOption(**vars(candidate)) for candidate in answer.candidates],
        unresolved_source_ids=answer.unresolved_source_ids,
        sources=[build_search_hit(source) for source in answer.sources],
    )
