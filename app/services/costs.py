"""Cost and GPU-hours reports over a window of simulated time (app/broker/costs.py does the maths)."""

from __future__ import annotations

from datetime import datetime

from app.broker.broker import Broker
from app.models.costs import CostReport


class CostWindowError(ValueError):
    pass


def build_cost_report(broker: Broker, start: datetime | None, end: datetime | None) -> CostReport:
    if start and end and end <= start:
        raise CostWindowError("end must be after start")
    return CostReport.model_validate(broker.costs.build_cost_report(start, end))
