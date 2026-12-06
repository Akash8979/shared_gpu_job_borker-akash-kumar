"""POST /retrieval/search shapes."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class SearchRequest(BaseModel):
    query: str | None = Field(default=None, min_length=1, description="Natural-language description of the problem")
    log: str | None = Field(default=None, min_length=1, description="Raw error log text")
    top_k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def require_exactly_one_input(self) -> SearchRequest:
        if (self.query is None) == (self.log is None):
            raise ValueError("Provide exactly one of 'query' or 'log'")
        return self


class SearchHit(BaseModel):
    id: str
    score: float
    team: str | None
    log: str
    resolution: str | None
    resolution_recorded: bool
    # "No resolution was recorded for this failure." when resolution is None.
    note: str | None = None


class SearchResponse(BaseModel):
    strategy: str
    weights: dict[str, float]
    low_confidence: bool = Field(description="True when even the best match is weak: likely no similar past failure")
    results: list[SearchHit]
