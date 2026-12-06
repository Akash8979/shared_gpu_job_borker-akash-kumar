"""GET /nodes and GET /nodes/{id} (app/services/nodes.py does the work)."""

from __future__ import annotations

from fastapi import Depends, HTTPException

from app.broker.broker import Broker
from app.models.nodes import NodeOut
from app.services import nodes as nodes_service
from app.views.dependencies import broker_for_request


def list_nodes(broker: Broker = Depends(broker_for_request)) -> list[NodeOut]:
    return nodes_service.list_nodes(broker)


def get_node(node_id: int, broker: Broker = Depends(broker_for_request)) -> NodeOut:
    try:
        return nodes_service.get_node(broker, node_id)
    except nodes_service.NodeNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": str(exc)}) from exc
