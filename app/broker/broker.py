"""broker: schedules GPU jobs onto simulated cloud nodes, for one database session.

    submit / cancel -> reconcile (scheduling pass, then idle reaper)
    advance time    -> event engine -> handle each event -> reconcile -> commit

The composition root: wires the clock, provider, lifecycle, scheduler, reaper and cost accounting
together, and translates provider and broker events into job and node state changes. The services
layer and trace replay only ever talk to this.

Per-run values (the queue policy, a replay's start time) are arguments; everything else is read
from app.settings at call time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.costs import CostAccountingService
from app.broker.events import IDLE_CHECK, JOB_FINISH, JOB_SUBMIT, RETRY_LAUNCH, EventEngine
from app.broker.fairness import build_queue_policy
from app.broker.idle_reaper import IdleReaper
from app.broker.lifecycle import JobLifecycle
from app.broker.provider import FakeCloudProvider, ProviderEvent
from app.broker.repository import Repository
from app.broker.scheduler import Scheduler
from app.broker.tables import IdempotencyRecord, Job, JobStatus, Node, NodeState, Priority, SimEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobRequest:
    team: str
    gpus: int
    estimated_minutes: float
    priority: Priority
    idempotency_key: str | None = None
    # Simulator ground truth for replayed trace rows; API jobs run for their estimate and succeed.
    simulated_runtime_minutes: float | None = None
    simulated_outcome: JobStatus = JobStatus.SUCCEEDED


class JobNotFound(Exception):
    def __init__(self, job_id: int) -> None:
        super().__init__(f"Job {job_id} not found")


class Broker:
    def __init__(self, session: Session, policy: str | None = None, simulation_start: datetime | None = None) -> None:
        self.session = session
        self.policy_name = policy or settings.SCHEDULING_POLICY
        self.repo = Repository(session)
        self.clock = SimulatedClock(session, simulation_start or settings.SIMULATION_START)
        self.provider = FakeCloudProvider(session, self.clock)
        self.lifecycle = JobLifecycle(session, self.clock)
        self.costs = CostAccountingService(session, self.clock)
        self.scheduler = Scheduler(
            session, self.clock, self.provider, self.lifecycle,
            build_queue_policy(self.policy_name, settings.PRIORITY_AGING_MINUTES),
        )
        self.reaper = IdleReaper(session, self.clock, self.terminate_node)
        self.engine = EventEngine(
            session, self.clock, self.provider, self.handle_provider_event, self.handle_broker_event,
            self.schedule_and_reap,
        )

    # -------------------------------------------------------------- commands

    def submit_job(self, request: JobRequest) -> tuple[Job, bool]:
        """(job, created). A repeated idempotency key returns the original job, created=False."""
        if request.idempotency_key and (existing := self.repo.find_job_by_idempotency_key(request.idempotency_key)):
            return existing, False
        now = self.clock.now()
        job = Job(
            team=request.team,
            requested_gpus=request.gpus,
            estimated_minutes=request.estimated_minutes,
            priority=request.priority,
            status=JobStatus.QUEUED,
            idempotency_key=request.idempotency_key,
            submitted_at=now,
            simulated_runtime_minutes=request.simulated_runtime_minutes,
            simulated_outcome=request.simulated_outcome,
        )
        try:
            # The unique constraints are the real guard: two requests racing with one key both pass
            # the lookup above, and the second insert fails here.
            with self.session.begin_nested():
                self.session.add(job)
                self.session.flush()
                if request.idempotency_key:
                    self.session.add(IdempotencyRecord(client_key=request.idempotency_key, job_id=job.id, created_at=now))
        except IntegrityError:
            return self.repo.find_job_by_idempotency_key(request.idempotency_key), False
        self.schedule_and_reap()
        return job, True

    def cancel_job(self, job_id: int, reason: str) -> Job:
        job = self.get_job(job_id)
        self.lifecycle.cancel_job(job, reason)
        self.schedule_and_reap()
        return job

    def get_job(self, job_id: int) -> Job:
        job = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    def advance(self, seconds: float = 0, minutes: float = 0) -> int:
        return self.engine.advance_to(self.clock.now() + timedelta(seconds=seconds, minutes=minutes))

    def run_until_idle(self) -> int:
        return self.engine.run_until_idle()

    def schedule_and_reap(self) -> None:
        """After every state change: place queued work, then reap idle nodes."""
        self.scheduler.run_scheduling_pass()
        self.reaper.reap_idle_nodes()
        self.session.flush()

    def terminate_node(self, node: Node, event_type: str) -> None:
        if node.state in (NodeState.TERMINATED, NodeState.FAILED):
            return
        provider_node = self.provider.terminate_node(node.provider_id)
        node.state = NodeState.TERMINATED
        node.terminated_at = provider_node.terminated_at
        self.costs.record_cost_event(node, event_type)

    # -------------------------------------------------------- event handlers

    def handle_provider_event(self, event: ProviderEvent) -> None:
        if event.kind == "CAPACITY_RECOVERED":
            self.clock.state.launch_backoff_until = None
            self.clock.state.launch_attempts = 0
            return
        node = self.repo.get_node_by_provider_id(event.provider_id)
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
            for allocation in self.repo.list_open_allocations(node.id):
                job = self.repo.get_job(allocation.job_id)
                self.lifecycle.finish_job(job, JobStatus.FAILED, "interrupted: interruptible node reclaimed by provider")
            node.state, node.terminated_at = NodeState.TERMINATED, event.at
            self.costs.record_cost_event(node, "RECLAIMED")
            logger.info("Interruptible node %s reclaimed at %s", node.provider_id, event.at)

    def handle_broker_event(self, event: SimEvent) -> None:
        if event.event_type == JOB_FINISH:
            job = self.repo.get_job(event.payload["job_id"])
            # A job cancelled or interrupted earlier leaves a stale finish event behind.
            if job.status == JobStatus.RUNNING:
                reasons = {JobStatus.FAILED: "job failed during execution", JobStatus.CANCELLED: "cancelled by submitter"}
                self.lifecycle.finish_job(job, job.simulated_outcome, reasons.get(job.simulated_outcome))
        elif event.event_type == JOB_SUBMIT:
            payload = event.payload
            self.submit_job(JobRequest(
                team=payload["team"],
                gpus=payload["gpus"],
                estimated_minutes=payload["estimated_minutes"],
                priority=Priority(payload["priority"]),
                idempotency_key=payload["idempotency_key"],
                simulated_runtime_minutes=payload["actual_minutes"],
                simulated_outcome=JobStatus(payload["outcome"]),
            ))
        elif event.event_type in (RETRY_LAUNCH, IDLE_CHECK):
            pass  # the wake-up is the point; schedule_and_reap runs after every event

    # --------------------------------------------------------------- queries

    def simulation_status(self) -> dict:
        state = self.clock.state
        return {
            "current_time": self.clock.now(),
            "queued_jobs": self.repo.count_jobs(JobStatus.QUEUED),
            "running_jobs": self.repo.count_jobs(JobStatus.RUNNING),
            "alive_nodes": self.repo.count_alive_nodes(),
            "pending_events": len(self.repo.list_pending_events()),
            "next_provider_event_at": self.provider.next_event_time(),
            "launch_backoff_until": state.launch_backoff_until,
            "launch_attempts": state.launch_attempts,
            "scheduling_policy": self.policy_name,
        }
