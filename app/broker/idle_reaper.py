"""Terminates READY nodes that have had no running jobs for the idle timeout.

A node is terminated at max(idle_since + IDLE_TIMEOUT_MINUTES, launched_at + MINIMUM_BILLING_MINUTES):
the provider bills the minimum anyway, so terminating earlier saves nothing and throws away
paid-for capacity. PROVISIONING, TERMINATING and ended nodes are never touched, and a node with an
open allocation is never idle.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.events import IDLE_CHECK
from app.broker.repository import Repository
from app.broker.tables import Node, NodeState


class IdleReaper:
    def __init__(self, session: Session, clock: SimulatedClock, terminate_node: Callable[[Node, str], None]) -> None:
        self.session = session
        self.clock = clock
        self.terminate_node = terminate_node
        self.repo = Repository(session)

    def termination_due_at(self, node: Node) -> datetime:
        return max(
            node.idle_since + timedelta(minutes=settings.IDLE_TIMEOUT_MINUTES),
            node.launched_at + timedelta(minutes=settings.MINIMUM_BILLING_MINUTES),
        )

    def reap_idle_nodes(self) -> list[int]:
        now = self.clock.now()
        allocated = self.repo.sum_allocated_gpus_by_node()
        terminated: list[int] = []
        for node in self.repo.list_nodes({NodeState.READY}):
            if allocated.get(node.id):
                continue
            if node.idle_since is None:
                node.idle_since = now
            due_at = self.termination_due_at(node)
            if now >= due_at:
                self.terminate_node(node, "IDLE_TERMINATION")
                terminated.append(node.id)
            elif not self.repo.has_pending_event(IDLE_CHECK, due_at, {"node_id": node.id}):
                self.repo.add_event(due_at, IDLE_CHECK, {"node_id": node.id})
        return terminated
