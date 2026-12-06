"""Load and validate the historical failure records and the labelled queries (JSONL).

Original IDs are kept. Malformed lines and duplicate IDs are collected and reported, never silently
dropped. An empty resolution means none was recorded: it becomes None and is never filled in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator


@dataclass
class LoadResult:
    records: list = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)


class FailureRecord(BaseModel):
    id: str = Field(min_length=1)
    log: str = Field(min_length=1)
    team: str | None = None
    resolution: str | None = None

    @field_validator("resolution", "team", mode="before")
    @classmethod
    def convert_blank_to_none(cls, value: str | None) -> str | None:
        if value is None or not str(value).strip():
            return None
        return str(value).strip()


class RetrievalQuery(BaseModel):
    qid: str
    query: str = Field(min_length=1)
    expected_ids: list[str] = Field(default_factory=list)


def load_jsonl_records(path: Path, model: type[BaseModel], id_field: str) -> LoadResult:
    result = LoadResult()
    seen: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = model.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as error:
                # Deliberate: a malformed line is reported and the rest of the file still loads.
                result.errors.append({"line": line_number, "error": str(error)})
                continue
            record_id = getattr(record, id_field)
            if record_id in seen:
                result.duplicate_ids.append(record_id)
                continue
            seen.add(record_id)
            result.records.append(record)
    return result


def load_failure_records(path: Path) -> LoadResult:
    return load_jsonl_records(path, FailureRecord, "id")


def load_retrieval_queries(path: Path) -> LoadResult:
    return load_jsonl_records(path, RetrievalQuery, "qid")
