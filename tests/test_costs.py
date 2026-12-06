from datetime import timedelta

import pytest

from app.broker.tables import Allocation, CostEvent, Job, JobStatus, Node, NodeState, Priority
from tests.conftest import T0, job

HOUR = timedelta(hours=1)


@pytest.fixture
def session(broker):
    return broker.session


def add_node(session, capacity=8, price=8.5, start=T0, end=T0 + HOUR, provider_id="p1") -> Node:
    node = Node(provider_id=provider_id, node_type="gpu-l", gpu_capacity=capacity, hourly_price=price,
                state=NodeState.TERMINATED, launched_at=start, terminated_at=end)
    session.add(node)
    session.flush()
    return node


def add_allocation(session, node, team, gpus, start=T0, end=T0 + HOUR) -> Allocation:
    owner = Job(team=team, requested_gpus=gpus, estimated_minutes=60, priority=Priority.NORMAL,
                status=JobStatus.SUCCEEDED, submitted_at=start)
    session.add(owner)
    session.flush()
    allocation = Allocation(job_id=owner.id, node_id=node.id, team=team, allocated_gpus=gpus, started_at=start, ended_at=end)
    session.add(allocation)
    session.flush()
    return allocation


def test_shared_node_cost_is_split_by_gpu_share(broker, session):
    node = add_node(session)
    add_allocation(session, node, "team-a", 4)
    add_allocation(session, node, "team-b", 2)
    report = broker.costs.build_cost_report(T0, T0 + HOUR)
    assert report["total_cost"] == pytest.approx(8.5)
    assert report["teams"]["team-a"]["cost"] == pytest.approx(4.25)
    assert report["teams"]["team-b"]["cost"] == pytest.approx(2.125)
    assert report["unallocated_idle_cost"] == pytest.approx(2.125)


def test_gpu_hours_use_requested_gpus_times_run_time(broker, session):
    node = add_node(session, end=T0 + 2 * HOUR)
    add_allocation(session, node, "team-a", 4, end=T0 + 2 * HOUR)
    assert broker.costs.build_cost_report(T0, T0 + 2 * HOUR)["teams"]["team-a"]["gpu_hours"] == pytest.approx(8.0)


def test_fully_idle_node_cost_is_unallocated(broker, session):
    add_node(session)
    report = broker.costs.build_cost_report(T0, T0 + HOUR)
    assert report["teams"] == {}
    assert report["unallocated_idle_cost"] == pytest.approx(8.5)


def test_minimum_billing_of_ten_minutes(broker, session):
    add_node(session, price=6.0, end=T0 + timedelta(minutes=3))
    assert broker.costs.build_cost_report(T0, T0 + HOUR)["total_cost"] == pytest.approx(1.0)  # 10 min of $6/h


def test_window_clips_nodes_and_jobs_crossing_its_edges(broker, session):
    node = add_node(session)
    add_allocation(session, node, "team-a", 8)
    report = broker.costs.build_cost_report(T0 + timedelta(minutes=30), T0 + timedelta(minutes=90))
    assert report["total_cost"] == pytest.approx(4.25)
    assert report["teams"]["team-a"]["cost"] == pytest.approx(4.25)
    assert report["teams"]["team-a"]["gpu_hours"] == pytest.approx(4.0)
    assert report["nodes"]["launched"] == 0  # launched before the window


def test_cost_includes_provisioning_and_idle_time_and_reconciles(broker):
    for index in range(12):
        broker.submit_job(job(team=f"team-{index % 3}", gpus=[1, 2, 4, 8][index % 4], minutes=20 + 7 * index))
    broker.advance(minutes=600)
    report = broker.costs.build_cost_report()
    team_total = sum(team["cost"] for team in report["teams"].values())
    assert team_total + report["unallocated_idle_cost"] == pytest.approx(report["total_cost"], abs=1e-3)
    assert report["unallocated_idle_cost"] > 0  # provisioning + idle before reaping

    expected_bill = 0.0
    for node in broker.repo.list_nodes():
        billed = max(node.terminated_at - node.launched_at, timedelta(minutes=10))
        expected_bill += billed.total_seconds() / 3600 * node.hourly_price
    assert report["total_cost"] == pytest.approx(expected_bill, abs=1e-3)


def test_cost_event_recorded_on_termination(broker):
    broker.submit_job(job(gpus=4, minutes=60))
    broker.advance(minutes=120)
    cost_event = broker.session.query(CostEvent).one()
    assert cost_event.event_type == "IDLE_TERMINATION"
    assert cost_event.allocated_team_cost == pytest.approx(4.5)
    assert cost_event.total_node_cost == pytest.approx(cost_event.allocated_team_cost + cost_event.idle_cost)
