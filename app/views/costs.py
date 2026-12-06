"""GET /costs?start=&end= (app/services/costs.py does the work).

Times are simulated, naive UTC, e.g. 2025-03-03T00:00:00. Defaults: the first launch to now.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import Depends, HTTPException

from app.broker.broker import Broker
from app.models.costs import CostReport
from app.services import costs as costs_service
from app.views.dependencies import broker_for_request


def get_costs(start: datetime | None = None, end: datetime | None = None,
              broker: Broker = Depends(broker_for_request)) -> CostReport:
    try:
        return costs_service.build_cost_report(broker, start, end)
    except costs_service.CostWindowError as exc:
        raise HTTPException(status_code=422, detail={"error": str(exc)}) from exc
