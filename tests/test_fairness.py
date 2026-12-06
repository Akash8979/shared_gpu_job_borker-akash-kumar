from datetime import timedelta

from app.broker.tables import Job, Priority
from app.broker.fairness import GlobalFifoPolicy, TeamRoundRobinPolicy
from tests.conftest import T0


def make_job(job_id, team, priority=Priority.NORMAL, minute=0):
    return Job(id=job_id, team=team, priority=priority, submitted_at=T0 + timedelta(minutes=minute), requested_gpus=1)


def ids(jobs):
    return [j.id for j in jobs]


def test_higher_priority_first():
    jobs = [make_job(1, "a", Priority.LOW), make_job(2, "a", Priority.NORMAL, 1), make_job(3, "a", Priority.HIGH, 2)]
    assert ids(TeamRoundRobinPolicy(aging_minutes=0).order_queue(jobs, T0)) == [3, 2, 1]


def test_round_robin_across_teams_and_fifo_within_team():
    jobs = [make_job(1, "a", minute=0), make_job(2, "a", minute=1), make_job(3, "a", minute=2),
            make_job(4, "b", minute=3), make_job(5, "c", minute=4), make_job(6, "b", minute=5)]
    assert ids(TeamRoundRobinPolicy(aging_minutes=0).order_queue(jobs, T0)) == [1, 4, 5, 2, 6, 3]


def test_aging_promotes_long_waiting_jobs():
    old_low = make_job(1, "a", Priority.LOW, minute=0)
    new_normal = make_job(2, "b", Priority.NORMAL, minute=200)
    now = T0 + timedelta(minutes=250)
    assert ids(TeamRoundRobinPolicy(aging_minutes=0).order_queue([old_low, new_normal], now)) == [2, 1]
    assert ids(TeamRoundRobinPolicy(aging_minutes=120).order_queue([old_low, new_normal], now)) == [1, 2]


def test_global_fifo_ignores_priority_and_team():
    jobs = [make_job(2, "a", Priority.HIGH, minute=5), make_job(1, "b", Priority.LOW, minute=0)]
    assert ids(GlobalFifoPolicy().order_queue(jobs, T0)) == [1, 2]
