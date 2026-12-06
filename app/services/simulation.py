"""Moving simulated time: process every event due up to the new time, then report where things stand."""

from __future__ import annotations

from app.broker.broker import Broker
from app.models.simulation import AdvanceRequest, AdvanceResponse, SimulationStatus


def advance_simulation(broker: Broker, payload: AdvanceRequest) -> AdvanceResponse:
    processed = broker.advance(seconds=payload.seconds, minutes=payload.minutes)
    return AdvanceResponse(events_processed=processed, status=SimulationStatus(**broker.simulation_status()))
