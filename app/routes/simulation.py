from __future__ import annotations

from fastapi import APIRouter

from app.models.simulation import AdvanceResponse
from app.views import simulation

router = APIRouter(prefix="/simulation", tags=["simulation"])
router.add_api_route("/advance", simulation.advance_simulation, methods=["POST"], response_model=AdvanceResponse)
