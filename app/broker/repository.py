"""Queries the broker's components share. Every read goes to the database; nothing is cached."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.broker.tables import (
    ALIVE_NODE_STATES,
    Allocation,
    IdempotencyRecord,
    Job,
    JobStatus,
    Node,
    NodeState,
    SimEvent,
)


class Repository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------ jobs

    def get_job(self, job_id: int) -> Job | None:
        return self.session.get(Job, job_id)

    def find_job_by_idempotency_key(self, key: str) -> Job | None:
        record = self.session.scalar(select(IdempotencyRecord).where(IdempotencyRecord.client_key == key))
        return self.session.get(Job, record.job_id) if record else None

    def list_jobs(self, status: JobStatus | None = None, team: str | None = None, limit: int = 500) -> list[Job]:
        query = select(Job).order_by(Job.id)
        if status:
            query = query.where(Job.status == status)
        if team:
            query = query.where(Job.team == team)
        return list(self.session.scalars(query.limit(limit)))

    def count_jobs(self, status: JobStatus) -> int:
        return self.session.scalar(select(func.count(Job.id)).where(Job.status == status))

    def list_queued_jobs(self) -> list[Job]:
        return list(self.session.scalars(
            select(Job).where(Job.status == JobStatus.QUEUED).order_by(Job.submitted_at, Job.id)
        ))

    # ----------------------------------------------------------------- nodes

    def get_node(self, node_id: int) -> Node | None:
        return self.session.get(Node, node_id)

    def get_node_by_provider_id(self, provider_id: str) -> Node:
        return self.session.scalars(select(Node).where(Node.provider_id == provider_id)).one()

    def list_nodes(self, states: set[NodeState] | None = None) -> list[Node]:
        query = select(Node).order_by(Node.id)
        if states:
            query = query.where(Node.state.in_(states))
        return list(self.session.scalars(query))

    def count_alive_nodes(self) -> int:
        return self.session.scalar(select(func.count(Node.id)).where(Node.state.in_(ALIVE_NODE_STATES)))

    # ----------------------------------------------------------- allocations

    def list_open_allocations(self, node_id: int | None = None) -> list[Allocation]:
        query = select(Allocation).where(Allocation.ended_at.is_(None))
        if node_id is not None:
            query = query.where(Allocation.node_id == node_id)
        return list(self.session.scalars(query))

    def get_open_allocation_for_job(self, job_id: int) -> Allocation | None:
        return self.session.scalar(
            select(Allocation).where(Allocation.job_id == job_id, Allocation.ended_at.is_(None))
        )

    def sum_allocated_gpus_by_node(self) -> dict[int, int]:
        allocated: dict[int, int] = defaultdict(int)
        for allocation in self.list_open_allocations():
            allocated[allocation.node_id] += allocation.allocated_gpus
        return allocated

    # ---------------------------------------------------------------- events

    def add_event(self, due_at: datetime, event_type: str, payload: dict) -> SimEvent:
        sim_event = SimEvent(due_at=due_at, event_type=event_type, payload=payload, processed=False)
        self.session.add(sim_event)
        return sim_event

    def list_pending_events(self) -> list[SimEvent]:
        return list(self.session.scalars(
            select(SimEvent).where(SimEvent.processed.is_(False)).order_by(SimEvent.due_at, SimEvent.id)
        ))

    def has_pending_event(self, event_type: str, due_at: datetime, payload: dict) -> bool:
        candidates = self.session.scalars(select(SimEvent).where(
            SimEvent.processed.is_(False), SimEvent.event_type == event_type, SimEvent.due_at == due_at
        ))
        return any(candidate.payload == payload for candidate in candidates)
