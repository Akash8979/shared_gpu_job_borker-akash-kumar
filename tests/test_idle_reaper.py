from datetime import timedelta

from app.broker.tables import CostEvent, NodeState
from tests.conftest import T0, job, open_broker


def test_idle_node_is_terminated_after_timeout(broker):
    submitted, _ = broker.submit_job(job(minutes=30))
    broker.advance(minutes=36)  # ready at 5, finished at 35
    node = broker.repo.get_node(submitted.node_id)
    assert node.state == NodeState.READY and node.idle_since == T0 + timedelta(minutes=35)
    broker.advance(minutes=10)
    assert node.state == NodeState.TERMINATED
    assert node.terminated_at == T0 + timedelta(minutes=45)
    assert broker.provider.get_node(node.provider_id).state == NodeState.TERMINATED


def test_node_with_running_job_is_never_reaped(broker):
    submitted, _ = broker.submit_job(job(minutes=300))
    broker.advance(minutes=120)
    assert broker.repo.get_node(submitted.node_id).state == NodeState.READY


def test_provisioning_node_is_not_reaped(broker):
    submitted, _ = broker.submit_job(job())
    broker.cancel_job(submitted.id, "not needed")  # the node is still booting and now has no work
    broker.advance(minutes=4)
    node = broker.repo.list_nodes()[0]
    assert node.state == NodeState.PROVISIONING
    broker.advance(minutes=20)
    assert node.state == NodeState.TERMINATED
    assert node.terminated_at == T0 + timedelta(minutes=15)  # ready at 5, idle timeout 10


def test_minimum_billing_delays_termination(configure):
    configure(IDLE_TIMEOUT_MINUTES=1)
    broker = open_broker()
    submitted, _ = broker.submit_job(job(minutes=1))
    broker.advance(minutes=30)  # ready 5, done 6, idle timeout would be 7, but 10 minutes are paid anyway
    node = broker.repo.get_node(submitted.node_id)
    assert node.terminated_at == T0 + timedelta(minutes=10)


def test_node_is_not_terminated_twice(broker):
    broker.submit_job(job(minutes=5))
    broker.advance(minutes=60)
    node = broker.repo.list_nodes()[0]
    terminated_at = node.terminated_at
    broker.nodes.reap_idle_nodes()
    broker.nodes.terminate_node(node, "IDLE_TERMINATION")
    assert node.terminated_at == terminated_at
    assert broker.session.query(CostEvent).count() == 1
