"""POST /retrieval/search (app/services/retrieval.py does the work).

Evaluation runs offline in scripts/run_retrieval_eval.py.
"""

from __future__ import annotations

from fastapi import Depends

from app.models.retrieval import SearchRequest, SearchResponse
from app.retrieval.retriever import FailureRetriever
from app.services import retrieval as retrieval_service
from app.views.dependencies import retriever_for_app


def search_failures(payload: SearchRequest, retriever: FailureRetriever = Depends(retriever_for_app)) -> SearchResponse:
    return retrieval_service.search_failures(retriever, payload)
