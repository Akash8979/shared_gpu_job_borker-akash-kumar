"""Search past failures (app/retrieval does the work)."""

from __future__ import annotations

from app import settings
from app.models.retrieval import SearchHit, SearchRequest, SearchResponse
from app.retrieval.ingestion import load_failure_records
from app.retrieval.retriever import FailureRetriever, SearchResult, configured_retrieval_weights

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
