"""Infrastructure cost and GPU-hours, computed from node and allocation time intervals.

BILLING
    Each node is billed for [launched_at, max(end, launched_at + MINIMUM_BILLING_MINUTES)) at
    hourly_price / 3600 per second. `end` is terminated_at, launch_failure_time, or now for a live
    node. That includes provisioning, idle time and the minimum-billing tail.

ATTRIBUTION
    Each second of a node's bill is split by GPU share: a job holding g of the node's C GPUs pays
    g / C of the price while it runs. Whatever is not allocated goes to "unallocated". So for any
    window, sum(team costs) + unallocated == total bill. Every interval is clipped to the window,
    so nodes and jobs crossing its edges are counted proportionally.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.tables import Allocation, CostEvent, Node, NodeState


@dataclass
class NodeCost:
    total: float = 0.0
    allocated: float = 0.0
    team_costs: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    team_gpu_hours: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    billed_hours: float = 0.0
    allocated_gpu_hours: float = 0.0

    @property
    def idle(self) -> float:
        return self.total - self.allocated


def overlap_seconds(start_a: datetime, end_a: datetime, start_b: datetime, end_b: datetime) -> float:
    return max(0.0, (min(end_a, end_b) - max(start_a, start_b)).total_seconds())


class CostAccountingService:
    def __init__(self, session: Session, clock: SimulatedClock) -> None:
        self.session = session
        self.clock = clock

    def billed_interval(self, node: Node) -> tuple[datetime, datetime]:
        end = node.terminated_at or node.launch_failure_time or self.clock.now()
        return node.launched_at, max(end, node.launched_at + timedelta(minutes=settings.MINIMUM_BILLING_MINUTES))

    def compute_node_cost(self, node: Node, allocations: list[Allocation], start: datetime, end: datetime) -> NodeCost:
        cost = NodeCost()
        bill_start, bill_end = self.billed_interval(node)
        billed_seconds = overlap_seconds(bill_start, bill_end, start, end)
        cost.total = billed_seconds * node.hourly_price / 3600
        cost.billed_hours = billed_seconds / 3600
        price_per_gpu_second = node.hourly_price / 3600 / node.gpu_capacity
        now = self.clock.now()
        for allocation in allocations:
            seconds = overlap_seconds(allocation.started_at, allocation.ended_at or now, start, end)
            team_cost = seconds * allocation.allocated_gpus * price_per_gpu_second
            gpu_hours = seconds * allocation.allocated_gpus / 3600
            cost.team_costs[allocation.team] += team_cost
            cost.team_gpu_hours[allocation.team] += gpu_hours
            cost.allocated += team_cost
            cost.allocated_gpu_hours += gpu_hours
        return cost

    def build_cost_report(self, start: datetime | None = None, end: datetime | None = None) -> dict:
        """Totals for [start, end); defaults are the first launch and now."""
        nodes = list(self.session.scalars(select(Node).order_by(Node.id)))
        allocations_by_node: dict[int, list[Allocation]] = defaultdict(list)
        for allocation in self.session.scalars(select(Allocation)):
            allocations_by_node[allocation.node_id].append(allocation)
        start = start or min((n.launched_at for n in nodes), default=self.clock.now())
        end = end or self.clock.now()

        total = idle = node_hours = billed_gpu_hours = allocated_gpu_hours = 0.0
        team_cost: dict[str, float] = defaultdict(float)
        team_gpu_hours: dict[str, float] = defaultdict(float)
        cost_by_type: dict[str, float] = defaultdict(float)
        for node in nodes:
            cost = self.compute_node_cost(node, allocations_by_node[node.id], start, end)
            total += cost.total
            idle += cost.idle
            node_hours += cost.billed_hours
            billed_gpu_hours += cost.billed_hours * node.gpu_capacity
            allocated_gpu_hours += cost.allocated_gpu_hours
            cost_by_type[node.node_type] += cost.total
            for team, value in cost.team_costs.items():
                team_cost[team] += value
            for team, value in cost.team_gpu_hours.items():
                team_gpu_hours[team] += value

        launched_in_window = [n for n in nodes if start <= n.launched_at < end]
        return {
            "window_start": start,
            "window_end": end,
            "total_cost": round(total, 4),
            "unallocated_idle_cost": round(idle, 4),
            "teams": {
                team: {"cost": round(team_cost[team], 4), "gpu_hours": round(team_gpu_hours[team], 4)}
                for team in sorted(set(team_cost) | set(team_gpu_hours))
            },
            "total_gpu_hours": round(allocated_gpu_hours, 4),
            "total_node_hours": round(node_hours, 4),
            "gpu_utilization": round(allocated_gpu_hours / billed_gpu_hours, 4) if billed_gpu_hours else 0.0,
            "nodes": {
                "launched": len(launched_in_window),
                "launch_failures": sum(1 for n in launched_in_window if n.state == NodeState.FAILED),
                "interruptible_launched": sum(1 for n in launched_in_window if n.is_interruptible),
                "cost_by_node_type": {k: round(v, 4) for k, v in sorted(cost_by_type.items())},
            },
        }

    def record_cost_event(self, node: Node, event_type: str) -> CostEvent:
        """Persist the node's whole-life bill when it stops being billed (audit trail)."""
        allocations = list(self.session.scalars(select(Allocation).where(Allocation.node_id == node.id)))
        bill_start, bill_end = self.billed_interval(node)
        cost = self.compute_node_cost(node, allocations, bill_start, bill_end)
        cost_event = CostEvent(
            node_id=node.id,
            start_time=bill_start,
            end_time=bill_end,
            total_node_cost=round(cost.total, 6),
            allocated_team_cost=round(cost.allocated, 6),
            idle_cost=round(cost.idle, 6),
            event_type=event_type,
        )
        self.session.add(cost_event)
        return cost_event
