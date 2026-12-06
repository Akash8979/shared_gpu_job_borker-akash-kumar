from __future__ import annotations

from fastapi import APIRouter

from app.models.nodes import NodeOut
from app.views import nodes

router = APIRouter(tags=["nodes"])
router.add_api_route("/nodes", nodes.list_nodes, methods=["GET"], response_model=list[NodeOut])
router.add_api_route("/nodes/{node_id}", nodes.get_node, methods=["GET"], response_model=NodeOut,
                     responses={404: {"description": "Node not found"}})
