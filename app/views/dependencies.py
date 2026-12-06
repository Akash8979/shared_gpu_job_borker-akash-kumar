"""What a request needs before its handler runs: a Broker on its own session, or the retriever.

Writes are serialised by one lock per app, so the simulated clock and the scheduler never interleave
between two requests. The session commits only after the handler returns; when the handler raises,
closing the session rolls everything back.
"""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request

from app.broker.broker import Broker
from app.retrieval.retriever import FailureRetriever
from app.services import retrieval as retrieval_service


def broker_for_request(request: Request) -> Iterator[Broker]:
    state = request.app.state
    with state.write_lock, state.session_factory() as session:
        yield Broker(session)
        session.commit()


def retriever_for_app(request: Request) -> FailureRetriever:
    """Built once per app from the failure logs, then only read, never mutated."""
    state = request.app.state
    if state.retriever is None:
        state.retriever = retrieval_service.build_failure_retriever()
    return state.retriever
