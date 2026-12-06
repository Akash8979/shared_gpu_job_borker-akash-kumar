"""Retrievers over historical failures. All rank by cosine similarity.

    word      TF-IDF over technical tokens (unigrams + bigrams), sublinear tf
    char      TF-IDF over character 3-5 grams within word boundaries: robust to token variants
    semantic  sentence-transformers embeddings, used only if the library and model load
    hybrid    weighted sum of the component cosines

The hybrid combines RAW cosines, not per-query min-max scores, so scores stay comparable across
queries and a low top score honestly signals a weak match (what the low-confidence flag reads).
The index is built once from the records and then searched any number of times, read-only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app import settings
from app.retrieval.ingestion import FailureRecord
from app.retrieval.preprocessing import (
    TOKEN_PATTERN,
    extract_signal_lines,
    find_boilerplate_signatures,
    normalize_text,
    redact_secrets,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    id: str
    score: float
    log: str
    resolution: str | None
    resolution_recorded: bool
    team: str | None


# A line in more than this share of the records is boilerplate.
_BOILERPLATE_DOCUMENT_FRACTION = 0.10
_SINGLE_STRATEGY_WEIGHTS = {"word": {"word": 1.0}, "char": {"char": 1.0}, "semantic": {"semantic": 1.0}}


def configured_retrieval_weights() -> dict[str, float]:
    """The weights settings.RETRIEVAL_STRATEGY selects."""
    if settings.RETRIEVAL_STRATEGY == "hybrid":
        return {"word": settings.RETRIEVAL_WORD_WEIGHT, "char": settings.RETRIEVAL_CHAR_WEIGHT,
                "semantic": settings.RETRIEVAL_SEMANTIC_WEIGHT}
    return _SINGLE_STRATEGY_WEIGHTS[settings.RETRIEVAL_STRATEGY]


class TfidfScorer:
    def __init__(self, documents: list[str], **vectorizer_options) -> None:
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, **vectorizer_options)
        self.matrix = self.vectorizer.fit_transform(documents)

    def score_documents(self, text: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([text]), self.matrix)[0]


class SemanticScorer:
    def __init__(self, documents: list[str], model_name: str) -> None:
        # Optional dependency: imported only when semantic retrieval is asked for.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode(documents, normalize_embeddings=True)

    def score_documents(self, text: str) -> np.ndarray:
        query = self.model.encode([text], normalize_embeddings=True)
        return np.clip(self.matrix @ query[0], 0.0, 1.0)


class FailureRetriever:
    def __init__(self, records: list[FailureRecord], weights: dict[str, float], expand_concepts: bool = True) -> None:
        self.records = records
        self.expand_concepts = expand_concepts
        self.boilerplate = find_boilerplate_signatures([r.log for r in records], _BOILERPLATE_DOCUMENT_FRACTION)
        signal_texts = [extract_signal_lines(r.log, self.boilerplate) for r in records]
        normalized = [normalize_text(text, expand_concepts) for text in signal_texts]
        self.scorers: dict[str, TfidfScorer | SemanticScorer] = {}
        if weights.get("word", 0) > 0:
            self.scorers["word"] = TfidfScorer(normalized, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2))
        if weights.get("char", 0) > 0:
            self.scorers["char"] = TfidfScorer(normalized, analyzer="char_wb", ngram_range=(3, 5))
        if weights.get("semantic", 0) > 0:
            try:
                # Embeddings read the raw signal lines: the model has its own tokenizer.
                self.scorers["semantic"] = SemanticScorer(signal_texts, settings.RETRIEVAL_EMBEDDING_MODEL)
            except Exception as error:
                # Deliberate fallback: lexical retrieval still works without the library or model.
                logger.warning("Semantic retrieval unavailable, falling back to lexical only: %s", error)
        self.weights = {name: weights[name] for name in self.scorers}
        if not self.weights:
            raise ValueError("No retriever could be built with the given weights")

    @property
    def semantic_available(self) -> bool:
        return "semantic" in self.scorers

    def score_records(self, text: str) -> np.ndarray:
        signal_text = extract_signal_lines(text, self.boilerplate)
        normalized = normalize_text(signal_text, self.expand_concepts)
        total_weight = sum(self.weights.values())
        combined = np.zeros(len(self.records))
        for name, weight in self.weights.items():
            query_text = signal_text if name == "semantic" else normalized
            combined += weight / total_weight * self.scorers[name].score_documents(query_text)
        return combined

    def search(self, text: str, top_k: int) -> list[SearchResult]:
        """Top-k records, best first; ties go by ID so the order is stable."""
        scores = self.score_records(text)
        ranked = sorted(range(len(self.records)), key=lambda i: (-scores[i], self.records[i].id))[:top_k]
        return [
            SearchResult(
                id=self.records[i].id,
                score=round(float(scores[i]), 4),
                log=redact_secrets(self.records[i].log),
                resolution=self.records[i].resolution,
                resolution_recorded=self.records[i].resolution is not None,
                team=self.records[i].team,
            )
            for i in ranked
        ]
