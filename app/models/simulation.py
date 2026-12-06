"""POST /simulation/advance, GET /simulation/status and POST /simulation/replay shapes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class AdvanceRequest(BaseModel):
    minutes: float = Field(default=0, ge=0)
    seconds: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def require_positive_step(self) -> AdvanceRequest:
        if self.minutes == 0 and self.seconds == 0:
            raise ValueError("Provide minutes or seconds greater than zero")
        return self


class SimulationStatus(BaseModel):
    current_time: datetime
    queued_jobs: int
    running_jobs: int
    alive_nodes: int
    pending_events: int
    next_provider_event_at: datetime | None
    launch_backoff_until: datetime | None
    launch_attempts: int
    scheduling_policy: str


class AdvanceResponse(BaseModel):
    events_processed: int
    status: SimulationStatus


class ReplayRequest(BaseModel):
    policies: list[Literal["team_round_robin", "global_fifo"]] = Field(
        default=["team_round_robin", "global_fifo"], min_length=1)
