import pytest

from app.broker.tables import Job, JobStatus, NodeState
from app.broker.lifecycle import InvalidTransition
from tests.conftest import job


def test_job_completes_after_its_runtime(broker):
    submitted, _ = broker.submit_job(job(minutes=30))
    broker.advance(minutes=5)
    started = submitted.started_at
    broker.advance(minutes=30)
    assert submitted.status == JobStatus.SUCCEEDED
    assert submitted.actual_minutes == 30
    assert (submitted.completed_at - started).total_seconds() == 30 * 60
    assert broker.repo.list_open_allocations() == []


def test_simulated_failure_and_cancellation_end_job_at_actual_minutes(broker):
    failing, _ = broker.submit_job(job(minutes=60, simulated_runtime_minutes=3, simulated_outcome=JobStatus.FAILED))
    cancelled, _ = broker.submit_job(job(team="beta", minutes=60, simulated_runtime_minutes=10,
                                         simulated_outcome=JobStatus.CANCELLED))
    broker.advance(minutes=20)
    assert failing.status == JobStatus.FAILED and failing.actual_minutes == 3 and failing.failure_reason
    assert cancelled.status == JobStatus.CANCELLED and cancelled.actual_minutes == 10


def test_cancel_queued_job_removes_it_from_scheduling(broker):
    submitted, _ = broker.submit_job(job(gpus=4))
    broker.cancel_job(submitted.id, "not needed")
    broker.advance(minutes=10)
    assert submitted.status == JobStatus.CANCELLED
    assert submitted.started_at is None and submitted.cancellation_reason == "not needed"
    assert broker.repo.list_queued_jobs() == []


def test_cancel_running_job_releases_gpus_and_starts_idle_timer(broker):
    submitted, _ = broker.submit_job(job(gpus=4, minutes=120))
    broker.advance(minutes=6)
    node = broker.repo.get_node(submitted.node_id)
    assert node.idle_since is None
    broker.cancel_job(submitted.id, "not needed")
    assert submitted.status == JobStatus.CANCELLED
    assert broker.repo.list_open_allocations(node.id) == []
    assert node.idle_since == broker.clock.now()
    assert node.state == NodeState.READY


def test_repeated_cancel_is_safe_and_terminal_jobs_cannot_change(broker):
    submitted, _ = broker.submit_job(job(minutes=10))
    broker.cancel_job(submitted.id, "not needed")
    broker.cancel_job(submitted.id, "not needed")
    assert submitted.status == JobStatus.CANCELLED

    done, _ = broker.submit_job(job(minutes=10))
    broker.advance(minutes=30)
    assert done.status == JobStatus.SUCCEEDED
    with pytest.raises(InvalidTransition):
        broker.cancel_job(done.id, "not needed")


@pytest.mark.parametrize("current,target", [
    (JobStatus.QUEUED, JobStatus.SUCCEEDED),
    (JobStatus.QUEUED, JobStatus.FAILED),
    (JobStatus.SUCCEEDED, JobStatus.RUNNING),
    (JobStatus.FAILED, JobStatus.CANCELLED),
    (JobStatus.CANCELLED, JobStatus.RUNNING),
])
def test_invalid_transitions_are_rejected(broker, current, target):
    with pytest.raises(InvalidTransition):
        broker.lifecycle.transition_job(Job(id=1, status=current), target)
