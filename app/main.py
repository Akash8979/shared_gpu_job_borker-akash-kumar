"""FastAPI application factory. Run with `uvicorn app.main:create_app --factory`.

    routes/    which URL calls which view (no handler code)
    views/     HTTP concerns: dependencies, status codes, errors -> HTTPException
    services/  the work a view asks for, in API shapes
    models/    request and response shapes
    broker/    the scheduler domain: provider, clock, events, scheduling, costs, replay
    retrieval/ RAG over past failures: ingestion, preprocessing, retriever, generator, evaluator

Everything a request needs hangs off app.state; there is no module-level mutable state, so a test
builds its own app after overriding app.settings.
"""

from __future__ import annotations

import logging
import threading

from fastapi import FastAPI

from app import settings
from app.database import create_database_engine, create_session_factory
from app.routes import costs, health, jobs, nodes, retrieval, simulation


def create_app() -> FastAPI:
    logging.basicConfig(level=settings.LOG_LEVEL)
    app = FastAPI(
        title="Shared GPU Job Broker",
        description="Schedules GPU jobs for Northwind Labs teams onto simulated cloud nodes.",
        version="1.0.0",
    )
    app.state.engine = create_database_engine(settings.DATABASE_URL)
    app.state.session_factory = create_session_factory(app.state.engine)
    app.state.write_lock = threading.Lock()
    # Built on first use from the data files, then read-only.
    app.state.retriever = None
    app.state.retrieval_evaluation = None
    for module in (jobs, nodes, costs, simulation, retrieval, health):
        app.include_router(module.router)
    return app
