"""POST/GET /jobs, GET /jobs/{id}, POST /jobs/{id}/cancel and GET /queue (app/services/jobs.py does the work)."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Response, status

from app.broker.broker import Broker
from app.broker.lifecycle import InvalidTransition
from app.broker.tables import JobStatus
from app.models.jobs import CancelRequest, JobCreate, JobOut, QueueOut
from app.services import jobs as jobs_service
from app.views.dependencies import broker_for_request


def submit_job(payload: JobCreate, response: Response, broker: Broker = Depends(broker_for_request)) -> JobOut:
    """201 for a new job; 200 with the original job when the idempotency key was seen before."""
    job, created = jobs_service.submit_job(broker, payload)
    if not created:
        response.status_code = status.HTTP_200_OK
    return job


def list_jobs(status: JobStatus | None = None, team: str | None = None, limit: int = 500,
              broker: Broker = Depends(broker_for_request)) -> list[JobOut]:
    return jobs_service.list_jobs(broker, status, team, limit)


def get_job(job_id: int, broker: Broker = Depends(broker_for_request)) -> JobOut:
    try:
        return jobs_service.get_job(broker, job_id)
    except jobs_service.JobNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": str(exc)}) from exc


def cancel_job(job_id: int, payload: CancelRequest | None = None, broker: Broker = Depends(broker_for_request)) -> JobOut:
    """Cancelling twice is safe; a job that already finished cannot be cancelled (409)."""
    try:
        return jobs_service.cancel_job(broker, job_id, payload)
    except jobs_service.JobNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": str(exc)}) from exc
    except InvalidTransition as exc:
        raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc


def get_queue(broker: Broker = Depends(broker_for_request)) -> QueueOut:
    return jobs_service.list_queue(broker)
