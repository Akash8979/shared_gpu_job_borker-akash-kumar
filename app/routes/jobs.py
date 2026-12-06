from __future__ import annotations

from fastapi import APIRouter

from app.models.jobs import JobOut, QueueOut
from app.views import jobs

router = APIRouter(tags=["jobs"])
router.add_api_route("/jobs", jobs.submit_job, methods=["POST"], response_model=JobOut, status_code=201,
                     responses={200: {"description": "Idempotency key seen before: the original job"}})
router.add_api_route("/jobs", jobs.list_jobs, methods=["GET"], response_model=list[JobOut])
router.add_api_route("/jobs/{job_id}", jobs.get_job, methods=["GET"], response_model=JobOut,
                     responses={404: {"description": "Job not found"}})
router.add_api_route("/jobs/{job_id}/cancel", jobs.cancel_job, methods=["POST"], response_model=JobOut,
                     responses={404: {"description": "Job not found"}, 409: {"description": "Job already finished"}})
router.add_api_route("/queue", jobs.get_queue, methods=["GET"], response_model=QueueOut)
