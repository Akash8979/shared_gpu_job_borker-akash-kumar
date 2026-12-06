"""Moving simulated time, the simulation's status, and trace replay.

Replay never touches the live database: each policy runs on its own in-memory database
(app/broker/replay.py), with the same trace, seed and provider settings.
"""

from __future__ import annotations

from app.broker import replay
from app.broker.broker import Broker
from app.models.simulation import AdvanceRequest, AdvanceResponse, ReplayRequest, SimulationStatus


def advance_simulation(broker: Broker, payload: AdvanceRequest) -> AdvanceResponse:
    processed = broker.advance(seconds=payload.seconds, minutes=payload.minutes)
    return AdvanceResponse(events_processed=processed, status=SimulationStatus(**broker.simulation_status()))


def read_simulation_status(broker: Broker) -> SimulationStatus:
    return SimulationStatus(**broker.simulation_status())


def replay_trace(payload: ReplayRequest | None) -> dict:
    policies = tuple(dict.fromkeys((payload or ReplayRequest()).policies))
    return replay.compare_policies(policies)
