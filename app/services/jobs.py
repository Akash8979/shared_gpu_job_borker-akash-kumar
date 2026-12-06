"""Job submission, cancellation and queries: API shapes in, broker calls, API shapes out."""

from __future__ import annotations

from app.broker.broker import Broker, JobNotFound, JobRequest
from app.broker.tables import JobStatus
from app.models.jobs import CancelRequest, JobCreate, JobOut, QueueOut

__all__ = ["JobNotFound", "cancel_job", "get_job", "list_jobs", "list_queue", "submit_job"]


def submit_job(broker: Broker, payload: JobCreate) -> tuple[JobOut, bool]:
    """(job, created): created is False when the idempotency key was seen before."""
    job, created = broker.submit_job(JobRequest(
        team=payload.team,
        gpus=payload.gpus,
        estimated_minutes=payload.estimated_minutes,
        priority=payload.priority,
        idempotency_key=payload.idempotency_key,
    ))
    return JobOut.model_validate(job), created


def cancel_job(broker: Broker, job_id: int, payload: CancelRequest | None) -> JobOut:
    return JobOut.model_validate(broker.cancel_job(job_id, (payload or CancelRequest()).reason))


def get_job(broker: Broker, job_id: int) -> JobOut:
    return JobOut.model_validate(broker.get_job(job_id))


def list_jobs(broker: Broker, status: JobStatus | None, team: str | None, limit: int) -> list[JobOut]:
    return [JobOut.model_validate(job) for job in broker.repo.list_jobs(status, team, limit)]


def list_queue(broker: Broker) -> QueueOut:
    """Queued jobs in the order the scheduler will consider them."""
    ordered = broker.scheduler.policy.order_queue(broker.repo.list_queued_jobs(), broker.clock.now())
    return QueueOut(policy=broker.policy_name, length=len(ordered),
                    jobs=[JobOut.model_validate(job) for job in ordered])
