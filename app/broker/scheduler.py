"""One scheduling pass: order the queue, place jobs on ready nodes, launch nodes for the rest.

WHAT IS HERE
    node selection      select_best_fit_node: the smallest free capacity that still fits
    node launching      launch_nodes_for_unplaced_jobs, sized by select_node_type
    retry handling      exponential backoff stored in sim_state, woken by one RETRY_LAUNCH event

WHAT IS NOT
    Job order (fairness.py), the job state change and allocation row (lifecycle.py), and the
    provider's rules (provider.py). Scheduling is non-preemptive: a running job is never stopped to
    make room for a higher-priority one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.events import RETRY_LAUNCH
from app.broker.fairness import QueuePolicy
from app.broker.lifecycle import JobLifecycle
from app.broker.provider import CapacityUnavailable, FakeCloudProvider, NodeLimitExceeded
from app.broker.repository import Repository
from app.broker.tables import Job, Node, NodeState, Priority
from app.settings import NodeType

logger = logging.getLogger(__name__)


@dataclass
class NodeCapacity:
    node: Node
    free_gpus: int


@dataclass
class PassResult:
    started_job_ids: list[int] = field(default_factory=list)
    launched_node_ids: list[int] = field(default_factory=list)
    waiting_job_ids: list[int] = field(default_factory=list)
    capacity_errors: int = 0


class Scheduler:
    def __init__(
        self,
        session: Session,
        clock: SimulatedClock,
        provider: FakeCloudProvider,
        lifecycle: JobLifecycle,
        policy: QueuePolicy,
    ) -> None:
        self.session = session
        self.clock = clock
        self.provider = provider
        self.lifecycle = lifecycle
        self.policy = policy
        self.repo = Repository(session)

    def run_scheduling_pass(self) -> PassResult:
        result = PassResult()
        ordered = self.policy.order_queue(self.repo.list_queued_jobs(), self.clock.now())
        allocated = self.repo.sum_allocated_gpus_by_node()
        ready = [NodeCapacity(n, n.gpu_capacity - allocated.get(n.id, 0)) for n in self.repo.list_nodes({NodeState.READY})]
        # Capacity still booting: a job that will fit there waits for it instead of launching more.
        provisioning = [NodeCapacity(n, n.gpu_capacity) for n in self.repo.list_nodes({NodeState.PROVISIONING})]

        unplaced: list[Job] = []
        for job in ordered:
            target = self.select_best_fit_node(ready, job)
            if target:
                self.lifecycle.start_job(job, target.node)
                target.free_gpus -= job.requested_gpus
                result.started_job_ids.append(job.id)
            elif reservation := self.select_best_fit_node(provisioning, job):
                reservation.free_gpus -= job.requested_gpus
                result.waiting_job_ids.append(job.id)
            else:
                unplaced.append(job)

        self.launch_nodes_for_unplaced_jobs(unplaced, provisioning, result)
        self.session.flush()
        return result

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

    def launch_nodes_for_unplaced_jobs(self, unplaced: list[Job], provisioning: list[NodeCapacity], result: PassResult) -> None:
        state = self.clock.state
        now = self.clock.now()
        for index, job in enumerate(unplaced):
            # A node launched earlier in this pass may already have room.
            if reservation := self.select_best_fit_node(provisioning, job):
                reservation.free_gpus -= job.requested_gpus
                result.waiting_job_ids.append(job.id)
                continue
            if state.launch_backoff_until and now < state.launch_backoff_until:
                result.waiting_job_ids.append(job.id)
                continue
            interruptible = settings.INTERRUPTIBLE_ENABLED and job.priority == Priority.LOW
            same_class_demand = sum(
                other.requested_gpus for other in unplaced[index:]
                if (settings.INTERRUPTIBLE_ENABLED and other.priority == Priority.LOW) == interruptible
            )
            node_type = self.select_node_type(job.requested_gpus, same_class_demand)
            try:
                node = self.launch_node(node_type, interruptible)
            except CapacityUnavailable:
                # Deliberate: keep placing on existing nodes; launches wait for the backoff.
                self.schedule_launch_retry()
                result.capacity_errors += 1
                result.waiting_job_ids.append(job.id)
                continue
            except NodeLimitExceeded:
                # Deliberate: the next event that frees a node runs another pass.
                result.waiting_job_ids.extend(j.id for j in unplaced[index:])
                return
            provisioning.append(NodeCapacity(node, node.gpu_capacity - job.requested_gpus))
            result.launched_node_ids.append(node.id)
            result.waiting_job_ids.append(job.id)

    def select_node_type(self, job_gpus: int, outstanding_demand: int) -> NodeType:
        """Cheapest node type that fits the job, sized up to cover the other unplaced jobs in this
        pass. Once most node slots are used, the largest type: the provider caps nodes, not GPUs."""
        by_size = sorted(settings.NODE_TYPES, key=lambda t: (t.gpu_capacity, t.hourly_price))
        if self.repo.count_alive_nodes() >= settings.MAX_ALIVE_NODES * settings.NODE_SLOT_SCARCITY_FRACTION:
            return by_size[-1]
        wanted = max(job_gpus, min(outstanding_demand, by_size[-1].gpu_capacity))
        return next(t for t in by_size if t.gpu_capacity >= wanted)

    def launch_node(self, node_type: NodeType, interruptible: bool) -> Node:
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
        self.clock.state.launch_attempts = 0
        self.clock.state.launch_backoff_until = None
        return node

    def schedule_launch_retry(self) -> None:
        """Back off base * 2^(attempts-1) minutes, capped; one RETRY_LAUNCH wake-up per window."""
        state = self.clock.state
        state.launch_attempts += 1
        delay = min(settings.RETRY_BACKOFF_BASE_MINUTES * 2 ** (state.launch_attempts - 1), settings.RETRY_BACKOFF_MAX_MINUTES)
        state.launch_backoff_until = self.clock.now() + timedelta(minutes=delay)
        self.repo.add_event(state.launch_backoff_until, RETRY_LAUNCH, {"attempt": state.launch_attempts})
        logger.info("Capacity unavailable; launches back off until %s (attempt %d)", state.launch_backoff_until, state.launch_attempts)
