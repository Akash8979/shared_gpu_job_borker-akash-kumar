"""Broker event types, their order, and the discrete-event loop that processes them.

Two sources are merged chronologically: the fake provider's due state changes and the broker's
persisted sim_events. Events due at the same timestamp run in this order:

    provider events   node ready / launch failed / reclaim notice / reclaimed / capacity
                      recovered: capacity changes are known before work is placed
    JOB_FINISH        frees GPUs before new work arrives
    JOB_SUBMIT
    RETRY_LAUNCH
    IDLE_CHECK        last, so a node that would receive work at this instant is not reaped

Ties within a type go by event id (insertion order). After each event the broker reconciles (one
scheduling pass and the idle reaper) and the transaction commits, so a crash or restart never
loses or repeats a processed event.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.orm import Session

from app.broker.clock import SimulatedClock
from app.broker.provider import FakeCloudProvider, ProviderEvent
from app.broker.repository import Repository
from app.broker.tables import SimEvent


@dataclass(frozen=True)
class DueEvent:
    at: datetime
    rank: int
    broker_event: SimEvent | None  # None means "provider events are due"


JOB_FINISH = "JOB_FINISH"
JOB_SUBMIT = "JOB_SUBMIT"
RETRY_LAUNCH = "RETRY_LAUNCH"
IDLE_CHECK = "IDLE_CHECK"

_PROVIDER_RANK = 0
_EVENT_RANK = {JOB_FINISH: 1, JOB_SUBMIT: 2, RETRY_LAUNCH: 3, IDLE_CHECK: 4}


class EventEngine:
    def __init__(
        self,
        session: Session,
        clock: SimulatedClock,
        provider: FakeCloudProvider,
        handle_provider_event: Callable[[ProviderEvent], None],
        handle_broker_event: Callable[[SimEvent], None],
        reconcile_after_event: Callable[[], None],
    ) -> None:
        self.session = session
        self.clock = clock
        self.provider = provider
        self.handle_provider_event = handle_provider_event
        self.handle_broker_event = handle_broker_event
        self.reconcile_after_event = reconcile_after_event
        self.repo = Repository(session)

    def find_next_due_event(self) -> DueEvent | None:
        candidates: list[DueEvent] = []
        provider_time = self.provider.next_event_time()
        if provider_time is not None:
            candidates.append(DueEvent(provider_time, _PROVIDER_RANK, None))
        pending = self.repo.list_pending_events()
        if pending:
            same_time = [e for e in pending if e.due_at == pending[0].due_at]
            first = min(same_time, key=lambda e: (_EVENT_RANK[e.event_type], e.id))
            candidates.append(DueEvent(first.due_at, _EVENT_RANK[first.event_type], first))
        return min(candidates, key=lambda d: (d.at, d.rank), default=None)

    def process_due_event(self, due: DueEvent) -> None:
        self.clock.set_time(max(due.at, self.clock.now()))
        if due.broker_event is None:
            for provider_event in self.provider.process_events():
                self.handle_provider_event(provider_event)
        else:
            due.broker_event.processed = True
            self.handle_broker_event(due.broker_event)
        self.reconcile_after_event()
        self.session.commit()

    def advance_to(self, target: datetime) -> int:
        """Process every event due up to and including target, then set the clock to target."""
        processed = 0
        while (due := self.find_next_due_event()) is not None and due.at <= target:
            self.process_due_event(due)
            processed += 1
        self.clock.set_time(max(target, self.clock.now()))
        self.reconcile_after_event()
        self.session.commit()
        return processed

    def run_until_idle(self, max_events: int = 1_000_000) -> int:
        """Process events until none are left (trace replay)."""
        processed = 0
        while (due := self.find_next_due_event()) is not None:
            if processed >= max_events:
                raise RuntimeError(f"Simulation did not settle within {max_events} events")
            self.process_due_event(due)
            processed += 1
        return processed
