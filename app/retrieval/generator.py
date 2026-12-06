"""Grounded answer generation: the "G" in RAG, without an LLM.

The answer is built only from the retrieved records, so it cannot state anything they do not contain:

    1. Retrieve the top-k similar failures.
    2. Best match below RETRIEVAL_LOW_CONFIDENCE_SCORE: say no similar failure was found.
    3. Only matches at or above that score count as evidence; weaker ones are still returned as
       sources but cannot recommend anything. Group the evidence by recorded resolution. A
       resolution's support is the sum of its members' scores, so a fix shared by several close
       matches beats one held by a single record.
    4. Recommend the best-supported resolution, cite its failure IDs, list the alternatives, and
       flag the answer ambiguous when the runner-up has RETRIEVAL_AMBIGUITY_RATIO of its support.
    5. Matches with no recorded resolution are reported as such; nothing is invented for them.

Why no LLM: the assignment rules out paid or external model services, and a template over retrieved
evidence is deterministic, testable and cannot hallucinate a fix.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

from app import settings
from app.retrieval.retriever import FailureRetriever, SearchResult


@dataclass(frozen=True)
class ResolutionCandidate:
    resolution: str
    support: float
    # This resolution's support / the support of all resolved evidence.
    share: float
    source_ids: list[str]


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    NO_CONFIDENT_MATCH = "no_confident_match"
    NO_RESOLUTION_RECORDED = "no_resolution_recorded"


@dataclass(frozen=True)
class GroundedAnswer:
    status: AnswerStatus
    answer: str
    recommended_resolution: str | None
    # The recommended resolution's share; 0 when nothing is recommended.
    confidence: float
    ambiguous: bool
    candidates: list[ResolutionCandidate] = field(default_factory=list)
    unresolved_source_ids: list[str] = field(default_factory=list)
    sources: list[SearchResult] = field(default_factory=list)


def build_grounded_answer(retriever: FailureRetriever, text: str, top_k: int = 5) -> GroundedAnswer:
    sources = retriever.search(text, top_k)
    if sources[0].score < settings.RETRIEVAL_LOW_CONFIDENCE_SCORE:
        return GroundedAnswer(
            status=AnswerStatus.NO_CONFIDENT_MATCH,
            answer=(f"No similar past failure was found (best similarity {sources[0].score:.2f}). "
                    "The failure history does not cover this question."),
            recommended_resolution=None, confidence=0.0, ambiguous=False, sources=sources,
        )

    evidence = [s for s in sources if s.score >= settings.RETRIEVAL_LOW_CONFIDENCE_SCORE]
    unresolved = [s.id for s in evidence if s.resolution is None]
    candidates = rank_recorded_resolutions(evidence)
    if not candidates:
        return GroundedAnswer(
            status=AnswerStatus.NO_RESOLUTION_RECORDED,
            answer=(f"Similar past failures were found ({', '.join(unresolved)}), "
                    "but no resolution was recorded for any of them."),
            recommended_resolution=None, confidence=0.0, ambiguous=False,
            unresolved_source_ids=unresolved, sources=sources,
        )

    best = candidates[0]
    ambiguous = len(candidates) > 1 and candidates[1].support >= settings.RETRIEVAL_AMBIGUITY_RATIO * best.support
    return GroundedAnswer(
        status=AnswerStatus.ANSWERED,
        answer=compose_answer_text(best, candidates[1:], unresolved, ambiguous),
        recommended_resolution=best.resolution,
        confidence=best.share,
        ambiguous=ambiguous,
        candidates=candidates,
        unresolved_source_ids=unresolved,
        sources=sources,
    )


def rank_recorded_resolutions(evidence: list[SearchResult]) -> list[ResolutionCandidate]:
    support: dict[str, float] = defaultdict(float)
    members: dict[str, list[str]] = defaultdict(list)
    for source in evidence:
        if source.resolution is not None:
            support[source.resolution] += source.score
            members[source.resolution].append(source.id)
    total = sum(support.values())
    ranked = sorted(support, key=lambda r: (-support[r], members[r][0]))
    return [
        ResolutionCandidate(resolution=r, support=round(support[r], 4),
                            share=round(support[r] / total, 4) if total else 0.0, source_ids=members[r])
        for r in ranked
    ]


def compose_answer_text(best: ResolutionCandidate, alternatives: list[ResolutionCandidate],
                        unresolved: list[str], ambiguous: bool) -> str:
    parts = [f"Recommended resolution: {best.resolution} "
             f"(recorded for {len(best.source_ids)} similar past failure(s): {', '.join(best.source_ids)})."]
    if ambiguous:
        parts.append("The evidence is split, so check the alternative below as well.")
    for alternative in alternatives:
        parts.append(f"Alternative: {alternative.resolution} ({', '.join(alternative.source_ids)}).")
    if unresolved:
        parts.append(f"Similar failures with no recorded resolution: {', '.join(unresolved)}.")
    return " ".join(parts)
