"""POST /simulation/advance, GET /simulation/status and POST /simulation/replay
(app/services/simulation.py does the work)."""

from __future__ import annotations

from fastapi import Depends

from app.broker.broker import Broker
from app.models.simulation import AdvanceRequest, AdvanceResponse, ReplayRequest, SimulationStatus
from app.services import simulation as simulation_service
from app.views.dependencies import broker_for_request


def advance_simulation(payload: AdvanceRequest, broker: Broker = Depends(broker_for_request)) -> AdvanceResponse:
    return simulation_service.advance_simulation(broker, payload)


def get_simulation_status(broker: Broker = Depends(broker_for_request)) -> SimulationStatus:
    return simulation_service.read_simulation_status(broker)


def replay_trace(payload: ReplayRequest | None = None) -> dict:
    """Replays data/01a_trace.csv per policy on isolated in-memory databases; the live one is untouched."""
    return simulation_service.replay_trace(payload)
