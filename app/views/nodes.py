"""GET /nodes (app/services/nodes.py does the work)."""

from __future__ import annotations

from fastapi import Depends

from app.broker.broker import Broker
from app.models.nodes import NodeOut
from app.services import nodes as nodes_service
from app.views.dependencies import broker_for_request


def list_nodes(broker: Broker = Depends(broker_for_request)) -> list[NodeOut]:
    return nodes_service.list_nodes(broker)
