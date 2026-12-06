from app.broker.tables import Job, JobStatus, Node, NodeState, Priority
from app.broker.scheduler import NodeCapacity
from tests.conftest import job, open_broker


def alive_nodes(broker):
    return broker.repo.list_nodes({NodeState.PROVISIONING, NodeState.READY, NodeState.TERMINATING})


def assert_no_over_allocation(broker):
    allocated = broker.repo.sum_allocated_gpus_by_node()
    for node in broker.repo.list_nodes():
        assert allocated.get(node.id, 0) <= node.gpu_capacity


def test_launches_node_and_keeps_job_queued_until_ready(broker):
    submitted, _ = broker.submit_job(job(gpus=4))
    nodes = alive_nodes(broker)
    assert len(nodes) == 1 and nodes[0].state == NodeState.PROVISIONING and nodes[0].node_type == "gpu-m"
    assert submitted.status == JobStatus.QUEUED
    broker.advance(minutes=5)
    assert submitted.status == JobStatus.RUNNING and submitted.node_id == nodes[0].id


def test_cheapest_fitting_node_type_is_launched():
    for gpus, expected in [(1, "gpu-s"), (2, "gpu-m"), (4, "gpu-m"), (8, "gpu-l")]:
        broker = open_broker()
        broker.submit_job(job(gpus=gpus))
        assert alive_nodes(broker)[0].node_type == expected


def test_places_job_on_existing_node_and_shares_it(broker):
    first, _ = broker.submit_job(job(gpus=2))
    broker.advance(minutes=5)
    second, _ = broker.submit_job(job(team="beta", gpus=2))
    assert second.status == JobStatus.RUNNING
    assert second.node_id == first.node_id
    assert len(broker.repo.list_nodes()) == 1
    assert_no_over_allocation(broker)


def test_best_fit_picks_smallest_sufficient_node(broker):
    node_a, node_b, node_c = (Node(id=i, is_interruptible=False, gpu_capacity=8) for i in (1, 2, 3))
    candidates = [NodeCapacity(node_c, 8), NodeCapacity(node_b, 4), NodeCapacity(node_a, 2)]
    two_gpu_job = Job(requested_gpus=2, priority=Priority.NORMAL)
    assert broker.scheduler.select_best_fit_node(candidates, two_gpu_job).node.id == 1
    eight_gpu_job = Job(requested_gpus=8, priority=Priority.NORMAL)
    assert broker.scheduler.select_best_fit_node(candidates, eight_gpu_job).node.id == 3
    assert broker.scheduler.select_best_fit_node(candidates[1:], eight_gpu_job) is None


def test_waiting_jobs_share_one_provisioning_node_instead_of_launching_more(broker):
    broker.submit_job(job(gpus=2))
    broker.submit_job(job(team="beta", gpus=2))
    broker.advance(minutes=1)
    nodes = alive_nodes(broker)
    assert len(nodes) == 1 and nodes[0].gpu_capacity == 4
    broker.advance(minutes=5)
    assert broker.simulation_status()["running_jobs"] == 2


def test_never_over_allocates_under_load(broker):
    for index in range(30):
        broker.submit_job(job(team=f"t{index % 3}", gpus=[1, 2, 4, 8][index % 4], minutes=30 + index))
    for _ in range(40):
        broker.advance(minutes=3)
        assert_no_over_allocation(broker)


def test_respects_maximum_node_count(configure):
    configure(MAX_ALIVE_NODES=2)
    broker = open_broker()
    for _ in range(5):
        broker.submit_job(job(gpus=8))
    assert len(alive_nodes(broker)) == 2
    broker.advance(minutes=10)
    assert len(alive_nodes(broker)) == 2
    assert broker.simulation_status()["queued_jobs"] == 3


def test_capacity_unavailable_backs_off_without_crashing(configure):
    configure(CAPACITY_BURST_PROBABILITY=1.0)
    broker = open_broker()
    submitted, _ = broker.submit_job(job(gpus=1))
    assert broker.repo.list_nodes() == []
    assert broker.clock.state.launch_attempts == 1
    assert broker.clock.state.launch_backoff_until is not None
    assert submitted.status == JobStatus.QUEUED

    configure(CAPACITY_BURST_PROBABILITY=0.0)  # provider recovers
    broker.advance(minutes=120)
    assert submitted.status in (JobStatus.RUNNING, JobStatus.SUCCEEDED)
    assert broker.clock.state.launch_attempts == 0


def test_failed_launch_keeps_job_queued_and_retries(configure):
    configure(LAUNCH_FAILURE_PROBABILITY=1.0)
    broker = open_broker()
    submitted, _ = broker.submit_job(job(gpus=1))
    broker.advance(minutes=15)
    states = [node.state for node in broker.repo.list_nodes()]
    assert states == [NodeState.FAILED, NodeState.PROVISIONING]  # failure recorded, replacement launched
    assert submitted.status == JobStatus.QUEUED and submitted.failure_reason is None

    configure(LAUNCH_FAILURE_PROBABILITY=0.0)
    broker.advance(minutes=30)
    assert submitted.status == JobStatus.RUNNING
    assert broker.repo.list_nodes()[0].launch_failure_time is not None


def test_low_priority_uses_interruptible_node_and_reclamation_fails_job(configure):
    configure(INTERRUPTIBLE_ENABLED=True, INTERRUPTIBLE_RECLAIM_RATE_PER_HOUR=1000.0)
    broker = open_broker()
    low, _ = broker.submit_job(job(gpus=4, minutes=120, priority=Priority.LOW))
    normal, _ = broker.submit_job(job(team="beta", gpus=1, minutes=120))
    nodes = broker.repo.list_nodes()
    interruptible = next(n for n in nodes if n.is_interruptible)
    assert interruptible.hourly_price == 4.5 * 0.35
    assert len(nodes) == 2  # the normal job never waits on interruptible capacity

    broker.advance(minutes=5)
    assert low.status == JobStatus.RUNNING and low.node_id == interruptible.id
    assert normal.node_id != interruptible.id
    broker.advance(minutes=1)  # reclaim notice: node is draining
    assert interruptible.state == NodeState.TERMINATING
    broker.advance(minutes=2)
    assert interruptible.state == NodeState.TERMINATED
    assert low.status == JobStatus.FAILED and low.failure_reason.startswith("interrupted")
    assert broker.repo.list_open_allocations(interruptible.id) == []
