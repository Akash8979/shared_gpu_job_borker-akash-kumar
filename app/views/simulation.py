"""POST /simulation/advance (app/services/simulation.py does the work).

Simulated time moves only here; trace replay runs offline in scripts/run_replay.py.
"""

from __future__ import annotations

from fastapi import Depends

from app.broker.broker import Broker
from app.models.simulation import AdvanceRequest, AdvanceResponse
from app.services import simulation as simulation_service
from app.views.dependencies import broker_for_request


def advance_simulation(payload: AdvanceRequest, broker: Broker = Depends(broker_for_request)) -> AdvanceResponse:
    return simulation_service.advance_simulation(broker, payload)
