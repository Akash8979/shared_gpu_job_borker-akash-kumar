"""POST /jobs, GET /jobs/{id}, POST /jobs/{id}/cancel and GET /queue shapes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.broker.tables import JobStatus, Priority


class JobCreate(BaseModel):
    team: str = Field(min_length=1, max_length=64)
    gpus: Literal[1, 2, 4, 8]
    estimated_minutes: float = Field(gt=0)
    priority: Priority = Priority.NORMAL
    # Required: the client makes one key per job and resends it on retry. Only the client can tell a
    # retry from a second job that looks the same.
    idempotency_key: str = Field(min_length=1, max_length=128)


class CancelRequest(BaseModel):
    reason: str = Field(default="cancelled by user", max_length=256)


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    team: str
    requested_gpus: int
    estimated_minutes: float
    actual_minutes: float | None
    priority: Priority
    status: JobStatus
    idempotency_key: str | None
    submitted_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    node_id: int | None
    failure_reason: str | None
    cancellation_reason: str | None


class QueueOut(BaseModel):
    policy: str
    length: int
    # In the order the scheduler will consider them.
    jobs: list[JobOut]
