"""The database tables, and the status enums they store.

Everything needed to recover after a restart is a row here: jobs, nodes, allocations, the provider's
own nodes and counters, pending events, the simulated clock and idempotency keys. No service keeps
important state in Python objects between calls.

Two views of a node, deliberately kept apart: `nodes` is the broker's (what it bills and schedules
on), `provider_nodes` is the fake provider's (its pending transitions). The provider never reads
broker tables, which keeps provider logic separate from scheduling logic.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class NodeState(str, Enum):
    PROVISIONING = "PROVISIONING"
    READY = "READY"
    TERMINATING = "TERMINATING"
    TERMINATED = "TERMINATED"
    FAILED = "FAILED"


# A TERMINATING node is still billed and still counts toward the provider's node limit.
ALIVE_NODE_STATES = {NodeState.PROVISIONING, NodeState.READY, NodeState.TERMINATING}


# ---------------------------------------------------------------------------
# Broker tables
# ---------------------------------------------------------------------------


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_submitted", "status", "submitted_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(64), index=True)
    requested_gpus: Mapped[int] = mapped_column(Integer)
    estimated_minutes: Mapped[float] = mapped_column(Float)
    # Measured run time, filled in when a job that ran reaches a terminal state.
    actual_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    priority: Mapped[Priority] = mapped_column(SqlEnum(Priority))
    status: Mapped[JobStatus] = mapped_column(SqlEnum(JobStatus), default=JobStatus.QUEUED)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    node_id: Mapped[int | None] = mapped_column(ForeignKey("nodes.id"), nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    cancellation_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Simulator ground truth: how long the job really runs and how it ends. The scheduler never
    # reads these; it only knows estimated_minutes.
    simulated_runtime_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    simulated_outcome: Mapped[JobStatus] = mapped_column(SqlEnum(JobStatus), default=JobStatus.SUCCEEDED)


class Node(Base):
    """Billing is derived from launched_at and terminated_at / launch_failure_time."""

    __tablename__ = "nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider_id: Mapped[str] = mapped_column(String(32), unique=True)
    node_type: Mapped[str] = mapped_column(String(16))
    gpu_capacity: Mapped[int] = mapped_column(Integer)
    hourly_price: Mapped[float] = mapped_column(Float)
    is_interruptible: Mapped[bool] = mapped_column(Boolean, default=False)
    state: Mapped[NodeState] = mapped_column(SqlEnum(NodeState), index=True)
    launched_at: Mapped[datetime] = mapped_column(DateTime)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    terminated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    idle_since: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    launch_failure_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Allocation(Base):
    """GPUs of one node held by one job. ended_at is NULL while the job runs."""

    __tablename__ = "allocations"
    __table_args__ = (Index("ix_allocations_node_open", "node_id", "ended_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"), unique=True)
    node_id: Mapped[int] = mapped_column(ForeignKey("nodes.id"))
    team: Mapped[str] = mapped_column(String(64), index=True)
    allocated_gpus: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class CostEvent(Base):
    """Audit record of a node's whole-life bill, written when the node stops being billed."""

    __tablename__ = "cost_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[int] = mapped_column(ForeignKey("nodes.id"), index=True)
    start_time: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[datetime] = mapped_column(DateTime)
    total_node_cost: Mapped[float] = mapped_column(Float)
    allocated_team_cost: Mapped[float] = mapped_column(Float)
    idle_cost: Mapped[float] = mapped_column(Float)
    event_type: Mapped[str] = mapped_column(String(32))


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_key: Mapped[str] = mapped_column(String(128), unique=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime)


class SimState(Base):
    """One row: the simulated clock and the launch retry backoff."""

    __tablename__ = "sim_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    current_time: Mapped[datetime] = mapped_column(DateTime)
    launch_attempts: Mapped[int] = mapped_column(Integer, default=0)
    launch_backoff_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class SimEvent(Base):
    """A pending or processed broker event (job submit / finish, launch retry, idle check)."""

    __tablename__ = "sim_events"
    __table_args__ = (Index("ix_sim_events_pending", "processed", "due_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    due_at: Mapped[datetime] = mapped_column(DateTime)
    event_type: Mapped[str] = mapped_column(String(32))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    processed: Mapped[bool] = mapped_column(Boolean, default=False)


# ---------------------------------------------------------------------------
# Fake provider tables
# ---------------------------------------------------------------------------


class ProviderState(Base):
    """One row: the launch counter that seeds every draw, and the current capacity-burst window."""

    __tablename__ = "provider_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    launch_counter: Mapped[int] = mapped_column(Integer, default=0)
    capacity_unavailable_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    burst_active: Mapped[bool] = mapped_column(Boolean, default=False)


class ProviderNode(Base):
    """next_transition_at is when this node's next state change is due."""

    __tablename__ = "provider_nodes"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    launch_seq: Mapped[int] = mapped_column(Integer)
    node_type: Mapped[str] = mapped_column(String(16))
    gpu_capacity: Mapped[int] = mapped_column(Integer)
    hourly_price: Mapped[float] = mapped_column(Float)
    is_interruptible: Mapped[bool] = mapped_column(Boolean, default=False)
    state: Mapped[NodeState] = mapped_column(SqlEnum(NodeState), index=True)
    launch_requested_at: Mapped[datetime] = mapped_column(DateTime)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    failed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    terminated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    will_fail: Mapped[bool] = mapped_column(Boolean, default=False)
    reclaim_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    next_transition_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, index=True)
