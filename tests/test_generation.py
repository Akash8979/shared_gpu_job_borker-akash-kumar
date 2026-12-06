"""Grounded answer generation: answers come only from retrieved records, with citations."""
import pytest
from fastapi.testclient import TestClient

from app import settings
from app.main import create_app
from app.retrieval.evaluator import evaluate_grounded_answers
from app.retrieval.generator import AnswerStatus, build_grounded_answer
from app.retrieval.ingestion import FailureRecord, RetrievalQuery, load_failure_records
from app.retrieval.retriever import FailureRetriever

LEXICAL = {"word": 0.5, "char": 0.5}
OOM_FIX = "Reduce batch size or request a larger GPU class; enable gradient checkpointing."


def answer_for(records, text, top_k):
    return build_grounded_answer(FailureRetriever(records, LEXICAL), text, top_k)


@pytest.fixture(scope="module")
def records():
    return load_failure_records(settings.FAILURE_LOGS_PATH).records


def test_answer_recommends_best_supported_resolution_with_citations(records, configure):
    configure(RETRIEVAL_LOW_CONFIDENCE_SCORE=0.05)
    answer = answer_for(records, "RuntimeError: CUDA error: out of memory", top_k=5)
    assert answer.status == AnswerStatus.ANSWERED
    assert answer.recommended_resolution == OOM_FIX
    source_ids = {s.id for s in answer.sources}
    cited = answer.candidates[0].source_ids
    assert cited and set(cited) <= source_ids
    assert all(cid in answer.answer for cid in cited)


def test_answer_never_contains_a_resolution_outside_the_sources(records, configure):
    configure(RETRIEVAL_LOW_CONFIDENCE_SCORE=0.05)
    answer = answer_for(records, "NCCL communicator was aborted on rank 3", top_k=5)
    allowed = {s.resolution for s in answer.sources if s.resolution}
    assert {c.resolution for c in answer.candidates} <= allowed


def test_matches_without_resolution_are_reported_not_invented(configure):
    configure(RETRIEVAL_LOW_CONFIDENCE_SCORE=0.3)
    records = [
        FailureRecord(id="X1", log="CUDA out of memory while allocating tensor", resolution=None),
        FailureRecord(id="X2", log="CUDA out of memory in forward pass", resolution=""),
        FailureRecord(id="X3", log="no space left on device", resolution="Clean scratch disk."),
    ]
    answer = answer_for(records, "CUDA out of memory", top_k=3)
    assert answer.status == AnswerStatus.NO_RESOLUTION_RECORDED
    assert answer.recommended_resolution is None
    assert set(answer.unresolved_source_ids) == {"X1", "X2"}
    assert "no resolution was recorded" in answer.answer


def test_off_topic_question_abstains(records):
    answer = answer_for(records, "where can I find the quarterly report", top_k=5)
    assert answer.status == AnswerStatus.NO_CONFIDENT_MATCH
    assert answer.recommended_resolution is None and answer.candidates == []
    assert len(answer.sources) == 5  # sources are still shown for transparency


def test_split_evidence_is_flagged_ambiguous(configure):
    configure(RETRIEVAL_LOW_CONFIDENCE_SCORE=0.05)
    records = [
        FailureRecord(id="A", log="Timed out waiting for response (30000 ms)", resolution="Retry with backoff."),
        FailureRecord(id="B", log="Timed out waiting for response (30000 ms)", resolution="Lower loader workers."),
    ]
    answer = answer_for(records, "Timed out waiting for response", top_k=2)
    assert answer.status == AnswerStatus.ANSWERED and answer.ambiguous
    assert len(answer.candidates) == 2 and answer.confidence == pytest.approx(0.5)


def test_answer_evaluation_scores_resolution_and_abstention():
    records = [
        FailureRecord(id="R1", log="CUDA out of memory", resolution="Reduce batch size."),
        FailureRecord(id="R2", log="no space left on device", resolution="Clean scratch disk."),
    ]
    queries = [
        RetrievalQuery(qid="Q1", query="CUDA out of memory", expected_ids=["R1"]),
        RetrievalQuery(qid="Q2", query="how do I rename my team", expected_ids=[]),
    ]
    report = evaluate_grounded_answers(FailureRetriever(records, LEXICAL), queries, records, top_k=2)
    assert report["resolution_accuracy_in_domain"] == 1.0
    assert report["abstention_accuracy_off_topic"] == 1.0
    assert report["incorrect"] == []


def test_answer_endpoint(configure):
    configure(RETRIEVAL_SEMANTIC_WEIGHT=0.0, RETRIEVAL_CHAR_WEIGHT=0.5, RETRIEVAL_WORD_WEIGHT=0.5)
    with TestClient(create_app()) as client:
        body = client.post("/retrieval/answer", json={"log": "Container exited with code 137 (OOMKilled)"}).json()
        assert body["status"] == "answered"
        assert body["recommended_resolution"] == OOM_FIX
        assert body["sources"] and body["candidates"][0]["source_ids"]
        unresolved = [s for s in body["sources"] if s["id"] in body["unresolved_source_ids"]]
        assert all(s["resolution"] is None for s in unresolved)
        off_topic = client.post("/retrieval/answer", json={"query": "how do I add a teammate to my group"}).json()
        assert off_topic["status"] == "no_confident_match"
        assert client.post("/retrieval/answer", json={"query": "a", "log": "b"}).status_code == 422
