"""Node queries, with each node's allocated and free GPUs."""

from __future__ import annotations

from app.broker.broker import Broker
from app.broker.tables import Node
from app.models.nodes import NodeOut


class NodeNotFound(Exception):
    def __init__(self, node_id: int) -> None:
        super().__init__(f"Node {node_id} not found")


def build_node_out(node: Node, allocated: dict[int, int]) -> NodeOut:
    allocated_gpus = allocated.get(node.id, 0)
    return NodeOut(
        id=node.id, provider_id=node.provider_id, node_type=node.node_type, gpu_capacity=node.gpu_capacity,
        hourly_price=node.hourly_price, is_interruptible=node.is_interruptible, state=node.state,
        launched_at=node.launched_at, ready_at=node.ready_at, terminated_at=node.terminated_at,
        idle_since=node.idle_since, launch_failure_time=node.launch_failure_time,
        allocated_gpus=allocated_gpus, free_gpus=node.gpu_capacity - allocated_gpus,
    )


def list_nodes(broker: Broker) -> list[NodeOut]:
    allocated = broker.repo.sum_allocated_gpus_by_node()
    return [build_node_out(node, allocated) for node in broker.repo.list_nodes()]


def get_node(broker: Broker, node_id: int) -> NodeOut:
    node = broker.repo.get_node(node_id)
    if node is None:
        raise NodeNotFound(node_id)
    return build_node_out(node, broker.repo.sum_allocated_gpus_by_node())
