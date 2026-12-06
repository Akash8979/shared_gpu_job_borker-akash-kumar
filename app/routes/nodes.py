from __future__ import annotations

from fastapi import APIRouter

from app.models.nodes import NodeOut
from app.views import nodes

router = APIRouter(tags=["nodes"])
router.add_api_route("/nodes", nodes.list_nodes, methods=["GET"], response_model=list[NodeOut])
