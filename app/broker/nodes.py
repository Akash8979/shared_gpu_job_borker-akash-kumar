"""Everything the broker does with nodes.

    capacity       list_free_capacity: free GPUs per node, from open allocations
    choosing       select_best_fit_node (which node gets a job), select_node_type (what to launch)
    launching      launch_node: ask the provider, record a PROVISIONING Node row
    tracking       apply_provider_event: READY / FAILED / TERMINATING / TERMINATED
    terminating    terminate_node: stop billing and write the cost event
    idle reaping   reap_idle_nodes

A node is terminated when idle at max(idle_since + IDLE_TIMEOUT_MINUTES, launched_at +
MINIMUM_BILLING_MINUTES): the provider bills the minimum anyway, so terminating earlier saves
nothing and throws away paid-for capacity.

NOT HERE: the cloud side of a node (boot delays, failures, reclaims) is the fake provider's
(provider.py), and the order jobs are placed in is the scheduler's.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.costs import CostAccountingService
from app.broker.events import IDLE_CHECK
from app.broker.provider import FakeCloudProvider, ProviderEvent
from app.broker.repository import Repository
from app.broker.tables import Job, Node, NodeState, Priority
from app.settings import NodeType

logger = logging.getLogger(__name__)


@dataclass
class NodeCapacity:
    node: Node
    free_gpus: int


class NodeManager:
    def __init__(self, session: Session, clock: SimulatedClock, provider: FakeCloudProvider,
                 costs: CostAccountingService) -> None:
        self.session = session
        self.clock = clock
        self.provider = provider
        self.costs = costs
        self.repo = Repository(session)

    # -------------------------------------------------------------- choosing

    def list_free_capacity(self, state: NodeState) -> list[NodeCapacity]:
        """Free GPUs of every node in the state, recomputed from open allocations."""
        allocated = self.repo.sum_allocated_gpus_by_node()
        return [NodeCapacity(node, node.gpu_capacity - allocated.get(node.id, 0)) for node in self.repo.list_nodes({state})]

    def select_best_fit_node(self, candidates: list[NodeCapacity], job: Job) -> NodeCapacity | None:
        """Smallest free capacity that fits. Interruptible nodes take only low-priority jobs, and
        low-priority jobs prefer them."""
        fitting = [
            c for c in candidates
            if c.free_gpus >= job.requested_gpus and (not c.node.is_interruptible or job.priority == Priority.LOW)
        ]
        if not fitting:
            return None
        return min(fitting, key=lambda c: (not c.node.is_interruptible, c.free_gpus, c.node.id))

    def select_node_type(self, job_gpus: int, outstanding_demand: int) -> NodeType:
        """Cheapest node type that fits the job, sized up to cover the other unplaced jobs in this
        pass. Once most node slots are used, the largest type: the provider caps nodes, not GPUs."""
        by_size = sorted(settings.NODE_TYPES, key=lambda t: (t.gpu_capacity, t.hourly_price))
        if self.repo.count_alive_nodes() >= settings.MAX_ALIVE_NODES * settings.NODE_SLOT_SCARCITY_FRACTION:
            return by_size[-1]
        wanted = max(job_gpus, min(outstanding_demand, by_size[-1].gpu_capacity))
        return next(t for t in by_size if t.gpu_capacity >= wanted)

    # ------------------------------------------------------------- launching

    def launch_node(self, node_type: NodeType, interruptible: bool) -> Node:
        """Raises the provider's CapacityUnavailable or NodeLimitExceeded; the scheduler handles them."""
        provider_node = self.provider.launch_node(node_type.name, interruptible)
        node = Node(
            provider_id=provider_node.id,
            node_type=provider_node.node_type,
            gpu_capacity=provider_node.gpu_capacity,
            hourly_price=provider_node.hourly_price,
            is_interruptible=provider_node.is_interruptible,
            state=NodeState.PROVISIONING,
            launched_at=provider_node.launch_requested_at,
        )
        self.session.add(node)
        self.session.flush()
        return node

    # -------------------------------------------------------------- tracking

    def apply_provider_event(self, node: Node, event: ProviderEvent) -> None:
        """Mirror a provider state change on the broker's Node row."""
        if event.kind == "NODE_READY":
            node.state, node.ready_at = NodeState.READY, event.at
        elif event.kind == "LAUNCH_FAILED":
            # Queued jobs stay QUEUED; the next scheduling pass launches a replacement.
            node.state, node.launch_failure_time = NodeState.FAILED, event.at
            self.costs.record_cost_event(node, "LAUNCH_FAILED")
            logger.info("Launch of %s failed at %s", node.provider_id, event.at)
        elif event.kind == "RECLAIM_NOTICE":
            # TERMINATING: still billed, but no new work is placed here.
            node.state = NodeState.TERMINATING
        elif event.kind == "NODE_RECLAIMED":
            node.state, node.terminated_at = NodeState.TERMINATED, event.at
            self.costs.record_cost_event(node, "RECLAIMED")
            logger.info("Interruptible node %s reclaimed at %s", node.provider_id, event.at)

    # ----------------------------------------------------------- terminating

    def terminate_node(self, node: Node, event_type: str) -> None:
        if node.state in (NodeState.TERMINATED, NodeState.FAILED):
            return
        provider_node = self.provider.terminate_node(node.provider_id)
        node.state = NodeState.TERMINATED
        node.terminated_at = provider_node.terminated_at
        self.costs.record_cost_event(node, event_type)

    # ---------------------------------------------------------- idle reaping

    def termination_due_at(self, node: Node) -> datetime:
        return max(
            node.idle_since + timedelta(minutes=settings.IDLE_TIMEOUT_MINUTES),
            node.launched_at + timedelta(minutes=settings.MINIMUM_BILLING_MINUTES),
        )

    def reap_idle_nodes(self) -> list[int]:
        """Terminate READY nodes idle past their due time; wake up later for the rest.
        PROVISIONING, TERMINATING and ended nodes are never touched."""
        now = self.clock.now()
        allocated = self.repo.sum_allocated_gpus_by_node()
        terminated: list[int] = []
        for node in self.repo.list_nodes({NodeState.READY}):
            if allocated.get(node.id):
                continue
            if node.idle_since is None:
                node.idle_since = now
            due_at = self.termination_due_at(node)
            if now >= due_at:
                self.terminate_node(node, "IDLE_TERMINATION")
                terminated.append(node.id)
            elif not self.repo.has_pending_event(IDLE_CHECK, due_at, {"node_id": node.id}):
                self.repo.add_event(due_at, IDLE_CHECK, {"node_id": node.id})
        return terminated
