"""One scheduling pass: order the queue, place jobs on nodes, launch nodes for the rest.

WHAT IS HERE
    the pass            run_scheduling_pass: ready node, else capacity still booting, else launch
    launching           launch_nodes_for_unplaced_jobs: one launch per job that still has no room
    retry handling      exponential backoff stored in sim_state, woken by one RETRY_LAUNCH event

WHAT IS NOT
    Job order (fairness.py), which node fits and what to launch (nodes.py), the job state change
    and allocation row (lifecycle.py), and the provider's rules (provider.py). Scheduling is
    non-preemptive: a running job is never stopped to make room for a higher-priority one.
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
from app.broker.nodes import NodeCapacity, NodeManager
from app.broker.provider import CapacityUnavailable, NodeLimitExceeded
from app.broker.repository import Repository
from app.broker.tables import Job, NodeState, Priority

logger = logging.getLogger(__name__)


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
        nodes: NodeManager,
        lifecycle: JobLifecycle,
        policy: QueuePolicy,
    ) -> None:
        self.session = session
        self.clock = clock
        self.nodes = nodes
        self.lifecycle = lifecycle
        self.policy = policy
        self.repo = Repository(session)

    def run_scheduling_pass(self) -> PassResult:
        result = PassResult()
        ordered = self.policy.order_queue(self.repo.list_queued_jobs(), self.clock.now())
        ready = self.nodes.list_free_capacity(NodeState.READY)
        # Capacity still booting: a job that will fit there waits for it instead of launching more.
        provisioning = self.nodes.list_free_capacity(NodeState.PROVISIONING)

        unplaced: list[Job] = []
        for job in ordered:
            target = self.nodes.select_best_fit_node(ready, job)
            if target:
                self.lifecycle.start_job(job, target.node)
                target.free_gpus -= job.requested_gpus
                result.started_job_ids.append(job.id)
            elif reservation := self.nodes.select_best_fit_node(provisioning, job):
                reservation.free_gpus -= job.requested_gpus
                result.waiting_job_ids.append(job.id)
            else:
                unplaced.append(job)

        self.launch_nodes_for_unplaced_jobs(unplaced, provisioning, result)
        self.session.flush()
        return result

    def launch_nodes_for_unplaced_jobs(self, unplaced: list[Job], provisioning: list[NodeCapacity], result: PassResult) -> None:
        state = self.clock.state
        now = self.clock.now()
        for index, job in enumerate(unplaced):
            # A node launched earlier in this pass may already have room.
            if reservation := self.nodes.select_best_fit_node(provisioning, job):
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
            node_type = self.nodes.select_node_type(job.requested_gpus, same_class_demand)
            try:
                node = self.nodes.launch_node(node_type, interruptible)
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
            # A launch went through, so the provider has capacity again.
            state.launch_attempts = 0
            state.launch_backoff_until = None
            provisioning.append(NodeCapacity(node, node.gpu_capacity - job.requested_gpus))
            result.launched_node_ids.append(node.id)
            result.waiting_job_ids.append(job.id)

    def schedule_launch_retry(self) -> None:
        """Back off base * 2^(attempts-1) minutes, capped; one RETRY_LAUNCH wake-up per window."""
        state = self.clock.state
        state.launch_attempts += 1
        delay = min(settings.RETRY_BACKOFF_BASE_MINUTES * 2 ** (state.launch_attempts - 1), settings.RETRY_BACKOFF_MAX_MINUTES)
        state.launch_backoff_until = self.clock.now() + timedelta(minutes=delay)
        self.repo.add_event(state.launch_backoff_until, RETRY_LAUNCH, {"attempt": state.launch_attempts})
        logger.info("Capacity unavailable; launches back off until %s (attempt %d)", state.launch_backoff_until, state.launch_attempts)
