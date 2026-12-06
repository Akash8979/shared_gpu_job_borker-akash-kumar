"""Offline evaluation of retrieval and grounded answers against the labelled queries.

KEPT APART FROM THE RUNTIME PIPELINE
    The retriever is built from failure logs only. expected_ids are read here, after retrieval,
    purely to score results; nothing at runtime ever sees them.

WHAT IS MEASURED
    Precision@K = relevant results in the top K / K, averaged over queries with non-empty
    expected_ids (queries with none are listed, not averaged). Hybrid weights are tuned on a grid
    and reported twice: in-sample (optimistic, only 18 labelled queries) and with leave-one-out
    cross-validation (weights chosen without the query being scored). Grounded answers are scored
    end to end: the right recorded resolution in-domain, and an abstention off-topic.
"""

from __future__ import annotations

from collections import Counter
from itertools import product

from app import settings
from app.retrieval.generator import AnswerStatus, build_grounded_answer
from app.retrieval.ingestion import FailureRecord, RetrievalQuery, load_failure_records, load_retrieval_queries
from app.retrieval.retriever import FailureRetriever, configured_retrieval_weights

# A labelled query under this Precision@5 is listed as poorly retrieved.
_POOR_PRECISION_AT_5 = 0.6
_GRID_STEP = 0.25
_COMPARED_STRATEGIES = {
    "word_tfidf": {"word": 1.0},
    "char_ngram_tfidf": {"char": 1.0},
    "semantic_embeddings": {"semantic": 1.0},
    "hybrid_lexical_equal": {"word": 0.5, "char": 0.5},
    "hybrid_all_equal": {"word": 1 / 3, "char": 1 / 3, "semantic": 1 / 3},
}


def precision_at_k(returned_ids: list[str], expected_ids: set[str], k: int) -> float | None:
    """None when there is nothing relevant to find: such queries are left out of the average."""
    if not expected_ids:
        return None
    return sum(1 for doc_id in returned_ids[:k] if doc_id in expected_ids) / k


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def evaluate_retrieval(retriever: FailureRetriever, queries: list[RetrievalQuery]) -> dict:
    per_query = []
    for query in queries:
        results = retriever.search(query.query, top_k=5)
        returned = [r.id for r in results]
        expected = set(query.expected_ids)
        per_query.append({
            "qid": query.qid,
            "query": query.query,
            "expected_ids": query.expected_ids,
            "returned_ids": returned,
            "top_score": results[0].score,
            "precision_at_3": precision_at_k(returned, expected, 3),
            "precision_at_5": precision_at_k(returned, expected, 5),
        })
    scored = [q for q in per_query if q["precision_at_3"] is not None]
    return {
        "weights": retriever.weights,
        "queries_scored": len(scored),
        "queries_without_relevant_records": [q["qid"] for q in per_query if q["precision_at_3"] is None],
        "precision_at_3": mean([q["precision_at_3"] for q in scored]),
        "precision_at_5": mean([q["precision_at_5"] for q in scored]),
        "poor_queries": [
            {"qid": q["qid"], "query": q["query"], "precision_at_5": q["precision_at_5"], "returned_ids": q["returned_ids"]}
            for q in scored if q["precision_at_5"] < _POOR_PRECISION_AT_5
        ],
        "per_query": per_query,
    }


def score_hybrid_weight_grid(records: list[FailureRecord], queries: list[RetrievalQuery]) -> dict[tuple, list[tuple[float, float]]]:
    """(word, char, semantic) -> [(P@3, P@5) per labelled query], for every grid point summing to 1.
    One index with all three scorers is built and reweighted, so embeddings are computed once."""
    grid = [round(i * _GRID_STEP, 2) for i in range(int(1 / _GRID_STEP) + 1)]
    retriever = FailureRetriever(records, {"word": 1.0, "char": 1.0, "semantic": 1.0})
    labelled = [q for q in queries if q.expected_ids]
    scores_by_weights: dict[tuple, list[tuple[float, float]]] = {}
    for word, char in product(grid, grid):
        semantic = round(1 - word - char, 2)
        weights = {k: v for k, v in {"word": word, "char": char, "semantic": semantic}.items() if v > 0}
        if semantic < 0 or not weights or not set(weights) <= set(retriever.scorers):
            continue
        retriever.weights = weights
        scores = []
        for query in labelled:
            returned = [r.id for r in retriever.search(query.query, top_k=5)]
            expected = set(query.expected_ids)
            scores.append((precision_at_k(returned, expected, 3), precision_at_k(returned, expected, 5)))
        scores_by_weights[(word, char, semantic)] = scores
    return scores_by_weights


def select_weights_leave_one_out(scores_by_weights: dict[tuple, list[tuple[float, float]]]) -> dict:
    """For each labelled query, the weights best on all the OTHER queries, scored on this one."""
    query_count = len(next(iter(scores_by_weights.values())))
    held_out_p3, held_out_p5, chosen = [], [], []
    for held_out in range(query_count):
        best = max(scores_by_weights, key=lambda weights: (
            sum(s[1] for i, s in enumerate(scores_by_weights[weights]) if i != held_out),
            sum(s[0] for i, s in enumerate(scores_by_weights[weights]) if i != held_out),
        ))
        chosen.append(best)
        held_out_p3.append(scores_by_weights[best][held_out][0])
        held_out_p5.append(scores_by_weights[best][held_out][1])
    return {
        "precision_at_3": mean(held_out_p3),
        "precision_at_5": mean(held_out_p5),
        "weights_chosen_per_fold": sorted({str(dict(zip(("word", "char", "semantic"), c))) for c in chosen}),
    }


# ---------------------------------------------------------------------------
# Grounded answers
# ---------------------------------------------------------------------------


def find_expected_resolution(query: RetrievalQuery, records_by_id: dict[str, FailureRecord]) -> str | None:
    """The most common recorded resolution among the query's relevant records."""
    recorded = [records_by_id[i].resolution for i in query.expected_ids if records_by_id[i].resolution]
    return Counter(recorded).most_common(1)[0][0] if recorded else None


def evaluate_grounded_answers(retriever: FailureRetriever, queries: list[RetrievalQuery], records: list[FailureRecord],
                              top_k: int = 5) -> dict:
    """In-domain: is the recommended resolution the labelled one? Off-topic: did it abstain?"""
    records_by_id = {r.id: r for r in records}
    per_query = []
    for query in queries:
        answer = build_grounded_answer(retriever, query.query, top_k)
        expected = find_expected_resolution(query, records_by_id)
        if query.expected_ids:
            correct = answer.status == AnswerStatus.ANSWERED and answer.recommended_resolution == expected
        else:
            correct = answer.status == AnswerStatus.NO_CONFIDENT_MATCH
        per_query.append({
            "qid": query.qid, "query": query.query, "labelled": bool(query.expected_ids), "status": answer.status.value,
            "recommended_resolution": answer.recommended_resolution, "expected_resolution": expected,
            "confidence": answer.confidence, "ambiguous": answer.ambiguous, "correct": correct,
        })
    in_domain = [q for q in per_query if q["labelled"]]
    off_topic = [q for q in per_query if not q["labelled"]]
    return {
        "resolution_accuracy_in_domain": mean([float(q["correct"]) for q in in_domain]),
        "abstention_accuracy_off_topic": mean([float(q["correct"]) for q in off_topic]),
        "in_domain_queries": len(in_domain),
        "off_topic_queries": len(off_topic),
        "incorrect": [q for q in per_query if not q["correct"]],
        "per_query": per_query,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def build_evaluation_report() -> dict:
    """Everything in reports/retrieval_evaluation.json, computed from the real data files."""
    records_load = load_failure_records(settings.FAILURE_LOGS_PATH)
    queries_load = load_retrieval_queries(settings.RETRIEVAL_QUERIES_PATH)
    records, queries = records_load.records, queries_load.records
    configured = configured_retrieval_weights()
    # Checked once, before any strategy is built: without the optional embedding model, a
    # semantic-only retriever cannot be built at all.
    semantic_available = FailureRetriever(records, {"semantic": 1.0, "char": 1.0}).semantic_available

    strategies = {}
    for name, weights in {**_COMPARED_STRATEGIES, "hybrid_configured": configured}.items():
        if weights.get("semantic", 0) > 0 and not semantic_available:
            strategies[name] = {"skipped": "semantic model unavailable"}
            continue
        strategies[name] = evaluate_retrieval(FailureRetriever(records, weights), queries)
    evaluated = {name: result for name, result in strategies.items() if "skipped" not in result}
    best = max(evaluated, key=lambda name: (evaluated[name]["precision_at_5"], evaluated[name]["precision_at_3"]))

    ablation = {}
    for name in ("word_tfidf", "char_ngram_tfidf", "hybrid_lexical_equal"):
        report = evaluate_retrieval(FailureRetriever(records, _COMPARED_STRATEGIES[name], expand_concepts=False), queries)
        ablation[name] = {"precision_at_3": report["precision_at_3"], "precision_at_5": report["precision_at_5"]}

    scores_by_weights = score_hybrid_weight_grid(records, queries)
    in_sample = sorted(
        ({"word": w, "char": c, "semantic": s,
          "precision_at_3": mean([p[0] for p in scores]), "precision_at_5": mean([p[1] for p in scores])}
         for (w, c, s), scores in scores_by_weights.items()),
        key=lambda row: (-row["precision_at_5"], -row["precision_at_3"]),
    )
    return {
        "data": {
            "failure_records": len(records),
            "records_without_resolution": [r.id for r in records if r.resolution is None],
            "malformed_record_lines": records_load.errors,
            "duplicate_record_ids": records_load.duplicate_ids,
            "queries": len(queries),
            "queries_with_expected_ids": sum(1 for q in queries if q.expected_ids),
        },
        "configured_strategy": {"strategy": settings.RETRIEVAL_STRATEGY, "weights": configured},
        "best_strategy": best,
        "summary": {
            name: result if "skipped" in result else {k: result[k] for k in ("precision_at_3", "precision_at_5")}
            for name, result in strategies.items()
        },
        "ablation_without_concept_expansion": ablation,
        "hybrid_weight_grid_in_sample": in_sample,
        "hybrid_leave_one_out": select_weights_leave_one_out(scores_by_weights),
        "grounded_answers": evaluate_grounded_answers(FailureRetriever(records, configured), queries, records),
        "strategies": strategies,
    }
