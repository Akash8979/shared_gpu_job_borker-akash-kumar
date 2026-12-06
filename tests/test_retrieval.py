import json

import pytest

from fastapi.testclient import TestClient

from app import settings
from app.main import create_app
from app.retrieval.evaluator import evaluate_retrieval, precision_at_k
from app.retrieval.ingestion import RetrievalQuery, load_failure_records, load_retrieval_queries
from app.retrieval.preprocessing import extract_signal_lines, normalize_text, redact_secrets
from app.retrieval.retriever import FailureRetriever

LEXICAL = {"word": 0.5, "char": 0.5}  # tests stay offline and fast: no embedding model


@pytest.fixture(scope="module")
def records():
    return load_failure_records(settings.FAILURE_LOGS_PATH).records


def test_jsonl_loading_validates_and_keeps_original_ids(tmp_path):
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join([
        json.dumps({"id": "A1", "team": "nlp", "log": "CUDA out of memory", "resolution": "Reduce batch size"}),
        json.dumps({"id": "A2", "log": "disk full", "resolution": "   "}),
        json.dumps({"id": "A3", "log": "no resolution key"}),
        "{not json",
        json.dumps({"id": "A4", "log": ""}),
        json.dumps({"id": "A1", "log": "duplicate id"}),
    ]))
    loaded = load_failure_records(path)
    assert [r.id for r in loaded.records] == ["A1", "A2", "A3"]
    assert loaded.records[1].resolution is None and loaded.records[2].resolution is None
    assert loaded.records[1].team is None
    assert len(loaded.errors) == 2 and loaded.duplicate_ids == ["A1"]


def test_real_files_load_completely(records):
    assert len(records) == 59
    assert {r.id for r in records if r.resolution is None} == {"F910", "F911", "F912"}
    assert len(load_retrieval_queries(settings.RETRIEVAL_QUERIES_PATH).records) == 24


def test_preprocessing_keeps_technical_tokens_and_drops_noise():
    log = "INFO epoch 3 started\nImportError: libcudnn.so.8: cannot open\nDEBUG heartbeat ok"
    signal = extract_signal_lines(log, boilerplate=set())
    assert signal == "ImportError: libcudnn.so.8: cannot open"
    text = normalize_text("torch.cuda.OutOfMemoryError at step 72781, exit code 137")
    assert "out of memory" in text and "137" in text and "72781" not in text and "concept_gpu_oom" in text
    assert "libcudnn.so.8" in normalize_text(signal)
    assert redact_secrets("env service_password=hunter2") == "env service_password=[REDACTED]"


def test_missing_resolution_is_returned_as_null_never_invented(records):
    retriever = FailureRetriever(records, LEXICAL)
    results = retriever.search("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 512 MiB", top_k=10)
    unresolved = [r for r in results if r.id in {"F910", "F911", "F912"}]
    assert unresolved
    assert all(r.resolution is None and r.resolution_recorded is False for r in unresolved)


def test_top_k_ranking_is_sorted_unique_and_relevant(records):
    retriever = FailureRetriever(records, LEXICAL)
    results = retriever.search("RuntimeError: CUDA out of memory", top_k=5)
    assert len(results) == 5
    assert len({r.id for r in results}) == 5
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    oom_ids = {"F001", "F002", "F003", "F004", "F005", "F006", "F910", "F911", "F912"}
    assert results[0].id in oom_ids
    assert len(retriever.search("anything", top_k=3)) == 3


def test_precision_at_k():
    returned = ["a", "b", "c", "d", "e"]
    assert precision_at_k(returned, {"a", "c", "x"}, 3) == pytest.approx(2 / 3)
    assert precision_at_k(returned, {"a", "c", "x"}, 5) == pytest.approx(2 / 5)
    assert precision_at_k(returned, set(), 3) is None


def test_queries_without_expected_ids_are_excluded_from_average(records):
    retriever = FailureRetriever(records, LEXICAL)
    queries = [
        RetrievalQuery(qid="Q1", query="RuntimeError: CUDA out of memory", expected_ids=["F001", "F002", "F003"]),
        RetrievalQuery(qid="Q2", query="how do I reset my password", expected_ids=[]),
    ]
    report = evaluate_retrieval(retriever, queries)
    assert report["queries_scored"] == 1
    assert report["queries_without_relevant_records"] == ["Q2"]
    per_query = {q["qid"]: q for q in report["per_query"]}
    assert report["precision_at_3"] == per_query["Q1"]["precision_at_3"]


def test_search_api_validation_and_null_resolution(configure):
    configure(RETRIEVAL_SEMANTIC_WEIGHT=0.0, RETRIEVAL_CHAR_WEIGHT=0.5, RETRIEVAL_WORD_WEIGHT=0.5)
    with TestClient(create_app()) as client:
        response = client.post("/retrieval/search", json={"log": "Container exited with code 137 (OOMKilled)", "top_k": 5})
        assert response.status_code == 200
        hits = response.json()["results"]
        assert len(hits) == 5
        unresolved = [h for h in hits if not h["resolution_recorded"]]
        assert unresolved and all(h["resolution"] is None and h["note"] for h in unresolved)
        assert response.json()["low_confidence"] is False
        off_topic = client.post("/retrieval/search", json={"query": "where can I find the quarterly report"}).json()
        assert off_topic["low_confidence"] is True
        assert client.post("/retrieval/search", json={"query": "x", "log": "y"}).status_code == 422
        assert client.post("/retrieval/search", json={"top_k": 5}).status_code == 422
        assert client.post("/retrieval/search", json={"query": "oom", "top_k": 0}).status_code == 422
        assert client.post("/retrieval/search", json={"query": "oom", "top_k": 500}).status_code == 422
