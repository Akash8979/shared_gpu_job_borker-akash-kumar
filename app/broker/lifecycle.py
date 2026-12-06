"""The job state machine: the only place a job's status changes.

    QUEUED  -> RUNNING | CANCELLED
    RUNNING -> SUCCEEDED | CANCELLED | FAILED

Terminal jobs never move again. Cancelling an already-cancelled job is a no-op, so a retried
cancel request is safe. A failed node launch is NOT a job failure: the job simply stays QUEUED.
"""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy.orm import Session

from app.broker.clock import SimulatedClock
from app.broker.events import JOB_FINISH
from app.broker.repository import Repository
from app.broker.tables import Allocation, Job, JobStatus, Node

ALLOWED_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.RUNNING: {JobStatus.SUCCEEDED, JobStatus.CANCELLED, JobStatus.FAILED},
}


class InvalidTransition(Exception):
    def __init__(self, job: Job, target: JobStatus) -> None:
        super().__init__(f"Job {job.id} cannot move from {job.status.value} to {target.value}")


class JobLifecycle:
    def __init__(self, session: Session, clock: SimulatedClock) -> None:
        self.session = session
        self.clock = clock
        self.repo = Repository(session)

    def transition_job(self, job: Job, target: JobStatus) -> None:
        if target not in ALLOWED_TRANSITIONS.get(job.status, set()):
            raise InvalidTransition(job, target)
        job.status = target

    def start_job(self, job: Job, node: Node) -> Allocation:
        """Allocate the job's GPUs on the node and schedule its simulated end."""
        now = self.clock.now()
        self.transition_job(job, JobStatus.RUNNING)
        job.started_at = now
        job.node_id = node.id
        node.idle_since = None
        allocation = Allocation(
            job_id=job.id, node_id=node.id, team=job.team, allocated_gpus=job.requested_gpus, started_at=now
        )
        self.session.add(allocation)
        # API jobs have no simulated runtime: they run for their estimate.
        runtime = job.simulated_runtime_minutes or job.estimated_minutes
        self.repo.add_event(now + timedelta(minutes=runtime), JOB_FINISH, {"job_id": job.id})
        return allocation

    def finish_job(self, job: Job, outcome: JobStatus, reason: str | None = None) -> None:
        """End a running job (SUCCEEDED, FAILED or CANCELLED) and release its GPUs."""
        self.transition_job(job, outcome)
        if outcome == JobStatus.FAILED:
            job.failure_reason = reason
        if outcome == JobStatus.CANCELLED:
            job.cancellation_reason = reason
        self._release_job_gpus(job)

    def cancel_job(self, job: Job, reason: str) -> Job:
        if job.status == JobStatus.CANCELLED:
            return job
        if job.status == JobStatus.QUEUED:
            self.transition_job(job, JobStatus.CANCELLED)
            job.cancellation_reason = reason
            job.completed_at = self.clock.now()
            return job
        self.finish_job(job, JobStatus.CANCELLED, reason)
        return job

    def _release_job_gpus(self, job: Job) -> None:
        """Close the job's allocation; a node left with no running jobs starts its idle timer."""
        now = self.clock.now()
        job.completed_at = now
        job.actual_minutes = (now - job.started_at).total_seconds() / 60
        allocation = self.repo.get_open_allocation_for_job(job.id)
        allocation.ended_at = now
        self.session.flush()
        if not self.repo.list_open_allocations(allocation.node_id):
            self.repo.get_node(allocation.node_id).idle_since = now
