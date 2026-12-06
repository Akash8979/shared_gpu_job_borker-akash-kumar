"""POST /retrieval/search, POST /retrieval/answer and GET /retrieval/evaluate
(app/services/retrieval.py does the work)."""

from __future__ import annotations

from fastapi import Depends, Request

from app.models.retrieval import AnswerResponse, SearchRequest, SearchResponse
from app.retrieval.retriever import FailureRetriever
from app.services import retrieval as retrieval_service
from app.views.dependencies import retriever_for_app


def search_failures(payload: SearchRequest, retriever: FailureRetriever = Depends(retriever_for_app)) -> SearchResponse:
    return retrieval_service.search_failures(retriever, payload)


def answer_from_failures(payload: SearchRequest, retriever: FailureRetriever = Depends(retriever_for_app)) -> AnswerResponse:
    """Retrieve similar failures, then recommend the best-supported recorded resolution, with citations."""
    return retrieval_service.answer_from_failures(retriever, payload)


def evaluate_retrieval(request: Request) -> dict:
    """Computed on first call, then cached for the app's lifetime: the data files do not change."""
    state = request.app.state
    if state.retrieval_evaluation is None:
        state.retrieval_evaluation = retrieval_service.build_evaluation_report()
    return state.retrieval_evaluation
