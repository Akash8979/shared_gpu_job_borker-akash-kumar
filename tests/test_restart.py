"""Restart recovery: everything is rebuilt from the SQLite file, nothing from memory."""
from app.broker.broker import Broker
from app.broker.tables import JobStatus, NodeState
from tests.conftest import job, open_broker


def close(broker: Broker) -> None:
    broker.session.commit()
    broker.session.close()
    broker.session.get_bind().dispose()


def test_restart_restores_time_nodes_allocations_and_events(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'broker.db'}"
    broker = open_broker(database_url)
    long_job, _ = broker.submit_job(job(gpus=4, minutes=120, key="a"))
    short_job, _ = broker.submit_job(job(team="beta", gpus=1, minutes=30, key="b"))
    broker.advance(minutes=10)
    before = {
        "time": broker.clock.now(),
        "nodes": [(n.provider_id, n.state, n.launched_at) for n in broker.repo.list_nodes()],
        "allocations": sorted((a.job_id, a.node_id) for a in broker.repo.list_open_allocations()),
        "events": len(broker.repo.list_pending_events()),
    }
    close(broker)

    restarted = open_broker(database_url)
    assert restarted.clock.now() == before["time"]
    assert [(n.provider_id, n.state, n.launched_at) for n in restarted.repo.list_nodes()] == before["nodes"]
    assert sorted((a.job_id, a.node_id) for a in restarted.repo.list_open_allocations()) == before["allocations"]
    assert len(restarted.repo.list_pending_events()) == before["events"]

    restarted.schedule_and_reap()  # must not launch duplicates or restart running jobs
    assert len(restarted.repo.list_nodes()) == len(before["nodes"])
    restarted.advance(minutes=200)
    assert restarted.get_job(long_job.id).status == JobStatus.SUCCEEDED
    assert restarted.get_job(short_job.id).status == JobStatus.SUCCEEDED
    assert len(restarted.repo.list_nodes()) == len(before["nodes"])

    duplicate, created = restarted.submit_job(job(gpus=4, key="a"))
    assert not created and duplicate.id == long_job.id
    close(restarted)


def test_restart_while_node_is_provisioning_does_not_launch_again(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'broker.db'}"
    broker = open_broker(database_url)
    queued, _ = broker.submit_job(job(gpus=8))
    broker.advance(minutes=2)
    close(broker)

    restarted = open_broker(database_url)
    restarted.advance(minutes=1)
    assert len(restarted.repo.list_nodes()) == 1
    restarted.advance(minutes=5)
    node = restarted.repo.list_nodes()[0]
    assert node.state == NodeState.READY
    assert restarted.get_job(queued.id).status == JobStatus.RUNNING
    assert restarted.provider.state.launch_counter == 1
    close(restarted)
