from __future__ import annotations

from fastapi import APIRouter

from app.models.retrieval import AnswerResponse, SearchResponse
from app.views import retrieval

router = APIRouter(prefix="/retrieval", tags=["retrieval"])
router.add_api_route("/search", retrieval.search_failures, methods=["POST"], response_model=SearchResponse)
router.add_api_route("/answer", retrieval.answer_from_failures, methods=["POST"], response_model=AnswerResponse)
router.add_api_route("/evaluate", retrieval.evaluate_retrieval, methods=["GET"])
