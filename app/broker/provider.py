"""A fake cloud provider driven entirely by simulated time.

ACCEPTED IS NOT READY
    `launch_node` returns at once with a PROVISIONING node, billed from that moment. READY (after
    4-8 minutes) or FAILED (reported after 15) arrives later through `process_events`, as it would
    from a real provider's API.

STATE
    Its own tables (provider_nodes, provider_state), never the broker's, so the provider survives
    restarts and knows nothing about jobs.

DETERMINISM
    Every random draw comes from Random(f"{seed}:{launch_sequence}:{purpose}") rather than a
    stateful generator. The launch counter is persisted, so the n-th launch gets the same outcome
    every run, including after a restart, without saving any RNG state.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import settings
from app.broker.clock import SimulatedClock
from app.broker.tables import ALIVE_NODE_STATES, NodeState, ProviderNode, ProviderState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderEvent:
    kind: str  # NODE_READY | LAUNCH_FAILED | RECLAIM_NOTICE | NODE_RECLAIMED | CAPACITY_RECOVERED
    at: datetime
    provider_id: str | None = None


class ProviderError(Exception):
    pass


class CapacityUnavailable(ProviderError):
    def __init__(self, until: datetime) -> None:
        super().__init__(f"Capacity unavailable until {until}")
        self.until = until


class NodeLimitExceeded(ProviderError):
    pass


class FakeCloudProvider:
    def __init__(self, session: Session, clock: SimulatedClock) -> None:
        self.session = session
        self.clock = clock
        self.state = session.get(ProviderState, 1)
        if self.state is None:
            self.state = ProviderState(id=1, launch_counter=0, burst_active=False)
            session.add(self.state)
            session.flush()

    def _seeded_random(self, launch_sequence: int, purpose: str) -> random.Random:
        return random.Random(f"{settings.RANDOM_SEED}:{launch_sequence}:{purpose}")

    # ------------------------------------------------------------- commands

    def launch_node(self, node_type: str, interruptible: bool = False) -> ProviderNode:
        """Accept a launch request; the node starts PROVISIONING."""
        spec = next(t for t in settings.NODE_TYPES if t.name == node_type)
        now = self.clock.now()
        alive = self.session.scalars(select(ProviderNode).where(ProviderNode.state.in_(ALIVE_NODE_STATES))).all()
        if len(alive) >= settings.MAX_ALIVE_NODES:
            raise NodeLimitExceeded(f"{len(alive)} nodes alive (limit {settings.MAX_ALIVE_NODES})")

        # Counted before the capacity check, so a refused attempt still moves the sequence on.
        self.state.launch_counter += 1
        sequence = self.state.launch_counter
        if self.state.capacity_unavailable_until and now < self.state.capacity_unavailable_until:
            raise CapacityUnavailable(self.state.capacity_unavailable_until)
        draw = self._seeded_random(sequence, "launch")
        if draw.random() < settings.CAPACITY_BURST_PROBABILITY:
            burst_minutes = draw.uniform(settings.CAPACITY_BURST_MIN_MINUTES, settings.CAPACITY_BURST_MAX_MINUTES)
            self.state.capacity_unavailable_until = now + timedelta(minutes=burst_minutes)
            self.state.burst_active = True
            logger.info("Capacity burst until %s", self.state.capacity_unavailable_until)
            raise CapacityUnavailable(self.state.capacity_unavailable_until)

        # Whether the launch fails is decided now and only revealed at the report time.
        will_fail = draw.random() < settings.LAUNCH_FAILURE_PROBABILITY
        if will_fail:
            transition = now + timedelta(minutes=settings.LAUNCH_FAILURE_REPORT_MINUTES)
        else:
            transition = now + timedelta(minutes=draw.uniform(settings.STARTUP_MIN_MINUTES, settings.STARTUP_MAX_MINUTES))
        node = ProviderNode(
            id=f"i-{sequence:06d}",
            launch_seq=sequence,
            node_type=spec.name,
            gpu_capacity=spec.gpu_capacity,
            hourly_price=spec.hourly_price * (settings.INTERRUPTIBLE_PRICE_FACTOR if interruptible else 1.0),
            is_interruptible=interruptible,
            state=NodeState.PROVISIONING,
            launch_requested_at=now,
            will_fail=will_fail,
            next_transition_at=transition,
        )
        self.session.add(node)
        self.session.flush()
        return node

    def terminate_node(self, provider_id: str) -> ProviderNode:
        """Terminate immediately; billing stops now. An already-ended node is left as it is."""
        node = self.get_node(provider_id)
        if node.state in (NodeState.TERMINATED, NodeState.FAILED):
            return node
        node.state = NodeState.TERMINATED
        node.terminated_at = self.clock.now()
        node.next_transition_at = None
        return node

    # -------------------------------------------------------------- queries

    def get_node(self, provider_id: str) -> ProviderNode:
        node = self.session.get(ProviderNode, provider_id)
        if node is None:
            raise ProviderError(f"Unknown node {provider_id}")
        return node

    def list_nodes(self, states: set[NodeState] | None = None) -> list[ProviderNode]:
        query = select(ProviderNode).order_by(ProviderNode.launch_seq)
        if states:
            query = query.where(ProviderNode.state.in_(states))
        return list(self.session.scalars(query))

    def next_event_time(self) -> datetime | None:
        candidates = list(self.session.scalars(
            select(ProviderNode.next_transition_at).where(ProviderNode.next_transition_at.is_not(None))
        ))
        if self.state.burst_active:
            candidates.append(self.state.capacity_unavailable_until)
        return min(candidates, default=None)

    # ----------------------------------------------------------------- time

    def advance_time(self, seconds: float = 0, minutes: float = 0) -> list[ProviderEvent]:
        self.clock.advance_time(seconds=seconds, minutes=minutes)
        return self.process_events()

    def process_events(self) -> list[ProviderEvent]:
        """Apply every state change due at or before the current simulated time, in time order."""
        now = self.clock.now()
        events: list[ProviderEvent] = []
        due = self.session.scalars(
            select(ProviderNode)
            .where(ProviderNode.next_transition_at.is_not(None), ProviderNode.next_transition_at <= now)
            .order_by(ProviderNode.next_transition_at, ProviderNode.launch_seq)
        ).all()
        for node in due:
            events.append(self._apply_due_transition(node))
        if self.state.burst_active and self.state.capacity_unavailable_until <= now:
            self.state.burst_active = False
            events.append(ProviderEvent("CAPACITY_RECOVERED", self.state.capacity_unavailable_until))
        return sorted(events, key=lambda e: e.at)

    def _apply_due_transition(self, node: ProviderNode) -> ProviderEvent:
        at = node.next_transition_at
        if node.state == NodeState.PROVISIONING and node.will_fail:
            node.state, node.failed_at, node.next_transition_at = NodeState.FAILED, at, None
            return ProviderEvent("LAUNCH_FAILED", at, node.id)
        if node.state == NodeState.PROVISIONING:
            node.state, node.ready_at, node.next_transition_at = NodeState.READY, at, None
            if node.is_interruptible:
                hours_until_reclaim = self._seeded_random(node.launch_seq, "reclaim").expovariate(
                    settings.INTERRUPTIBLE_RECLAIM_RATE_PER_HOUR
                )
                notice = timedelta(minutes=settings.INTERRUPTIBLE_NOTICE_MINUTES)
                node.reclaim_at = at + max(timedelta(hours=hours_until_reclaim), notice)
                node.next_transition_at = node.reclaim_at - notice
            return ProviderEvent("NODE_READY", at, node.id)
        if node.state == NodeState.READY:
            # Only interruptible nodes have a transition while READY: the reclaim notice.
            node.state, node.next_transition_at = NodeState.TERMINATING, node.reclaim_at
            return ProviderEvent("RECLAIM_NOTICE", at, node.id)
        node.state, node.terminated_at, node.next_transition_at = NodeState.TERMINATED, at, None
        return ProviderEvent("NODE_RECLAIMED", at, node.id)
