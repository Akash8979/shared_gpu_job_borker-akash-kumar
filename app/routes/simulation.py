from __future__ import annotations

from fastapi import APIRouter

from app.models.simulation import AdvanceResponse, SimulationStatus
from app.views import simulation

router = APIRouter(prefix="/simulation", tags=["simulation"])
router.add_api_route("/advance", simulation.advance_simulation, methods=["POST"], response_model=AdvanceResponse)
router.add_api_route("/status", simulation.get_simulation_status, methods=["GET"], response_model=SimulationStatus)
router.add_api_route("/replay", simulation.replay_trace, methods=["POST"])
