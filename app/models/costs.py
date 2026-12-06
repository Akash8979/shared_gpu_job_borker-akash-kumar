"""GET /costs shapes."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class TeamCost(BaseModel):
    cost: float
    gpu_hours: float


class NodeStats(BaseModel):
    launched: int
    launch_failures: int
    interruptible_launched: int
    cost_by_node_type: dict[str, float]


class CostReport(BaseModel):
    window_start: datetime
    window_end: datetime
    total_cost: float
    unallocated_idle_cost: float
    teams: dict[str, TeamCost]
    total_gpu_hours: float
    total_node_hours: float
    gpu_utilization: float
    nodes: NodeStats
