"""Shared fixtures. Every test starts from a deterministic provider and an in-memory database.

Settings are overridden with monkeypatch on app.settings, which the code reads at call time, so a
test can also change one mid-test (e.g. the provider recovering from a capacity burst).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app import settings
from app.broker.broker import Broker, JobRequest
from app.broker.tables import Priority
from app.database import create_database_engine, create_session_factory
from app.main import create_app

T0 = datetime(2025, 3, 3, 0, 0, 0)

# Fixed 5-minute startup, no random failures, no bursts, no interruptible nodes, no aging.
_DETERMINISTIC_SETTINGS = {
    "DATABASE_URL": "sqlite://",
    "SIMULATION_START": T0,
    "RANDOM_SEED": 7,
    "STARTUP_MIN_MINUTES": 5.0,
    "STARTUP_MAX_MINUTES": 5.0,
    "LAUNCH_FAILURE_PROBABILITY": 0.0,
    "CAPACITY_BURST_PROBABILITY": 0.0,
    "INTERRUPTIBLE_ENABLED": False,
    "PRIORITY_AGING_MINUTES": 0.0,
}


@pytest.fixture(autouse=True)
def deterministic_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in _DETERMINISTIC_SETTINGS.items():
        monkeypatch.setattr(settings, name, value)


@pytest.fixture
def configure(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """configure(MAX_ALIVE_NODES=2, ...): override settings for this test only."""
    def apply_overrides(**overrides: object) -> None:
        for name, value in overrides.items():
            monkeypatch.setattr(settings, name, value)
    return apply_overrides


def open_broker(database_url: str = "sqlite://") -> Broker:
    return Broker(create_session_factory(create_database_engine(database_url))())


def job(team: str = "alpha", gpus: int = 1, minutes: float = 60, priority: Priority = Priority.NORMAL,
        key: str | None = None, **simulated: object) -> JobRequest:
    return JobRequest(team=team, gpus=gpus, estimated_minutes=minutes, priority=priority, idempotency_key=key, **simulated)


@pytest.fixture
def broker() -> Iterator[Broker]:
    broker = open_broker()
    yield broker
    broker.session.close()


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client
