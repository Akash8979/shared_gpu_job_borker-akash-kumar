"""GET /nodes and GET /nodes/{id} shapes."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from app.broker.tables import NodeState


class NodeOut(BaseModel):
    id: int
    provider_id: str
    node_type: str
    gpu_capacity: int
    hourly_price: float
    is_interruptible: bool
    state: NodeState
    launched_at: datetime
    ready_at: datetime | None
    terminated_at: datetime | None
    idle_since: datetime | None
    launch_failure_time: datetime | None
    allocated_gpus: int
    free_gpus: int
