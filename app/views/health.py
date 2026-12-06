"""GET /health: liveness only."""

from __future__ import annotations


def get_health() -> dict:
    return {"status": "ok"}
