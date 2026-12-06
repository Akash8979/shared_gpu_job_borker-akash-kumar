from __future__ import annotations

from fastapi import APIRouter

from app.models.costs import CostReport
from app.views import costs

router = APIRouter(tags=["costs"])
router.add_api_route("/costs", costs.get_costs, methods=["GET"], response_model=CostReport)
