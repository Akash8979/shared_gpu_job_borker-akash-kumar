"""Trace replay: the synthetic week, fed through the real Broker on a fresh in-memory database.

HOW 01a_trace.csv IS READ
    - Offsets (+01:00, -07:00, Z) are converted to naive UTC.
    - Rows replay in UTC order, CSV line breaking ties; the file itself is not sorted.
    - Rows failing the API's own validation (gpus=3, gpus=16) are rejected and listed with a reason.
    - Exact duplicate rows get the same idempotency key (a hash of the row), so the broker's own
      idempotency logic collapses them into one job. They are counted, never silently dropped.
    - failed / cancelled rows run like any job and end at start + actual_minutes with that outcome,
      so they still contribute queue wait, GPU time and cost.

Wait percentiles use the nearest-rank method: the value at rank ceil(p/100 * n) of the sorted waits.
started_within_10_minutes answers the ML engineers' ask; jobs_sharing_a_node_with_another_team
measures how often the Security team's isolation wish is not met.
"""

from __future__ import annotations

import csv
import hashlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import select

from app import settings
from app.broker.broker import Broker
from app.broker.events import JOB_SUBMIT
from app.broker.tables import Allocation, JobStatus
from app.database import create_database_engine, create_session_factory
from app.models.jobs import JobCreate


@dataclass(frozen=True)
class TraceRow:
    line: int
    submitted_at: datetime
    team: str
    gpus: int
    estimated_minutes: float
    actual_minutes: float
    priority: str
    outcome: str
    idempotency_key: str


@dataclass
class TraceLoad:
    rows: list[TraceRow] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    duplicates: list[dict] = field(default_factory=list)
    timezone_converted: int = 0
    out_of_order: int = 0
    total_rows: int = 0


OUTCOMES = {"succeeded": JobStatus.SUCCEEDED, "failed": JobStatus.FAILED, "cancelled": JobStatus.CANCELLED}
POLICIES = ("team_round_robin", "global_fifo")
_COMPARED_METRICS = ("total_cost", "idle_cost", "total_gpu_hours", "gpu_utilization", "nodes_launched", "node_launch_failures",
                     "jobs_sharing_a_node_with_another_team")
_COMPARED_WAITS = ("average_wait_minutes", "p50_wait_minutes", "p90_wait_minutes", "p95_wait_minutes", "max_wait_minutes",
                   "started_within_10_minutes")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def parse_trace_timestamp(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp has no timezone")
    return parsed.astimezone(timezone.utc).replace(tzinfo=None)


def parse_trace_row(line: int, record: dict[str, str]) -> TraceRow:
    submitted_at = parse_trace_timestamp(record["submitted_at"])
    # The replay plays the client, so it supplies the key: a hash of the whole row, so an exact
    # duplicate row is a retry of the same job.
    raw_identity = "|".join(record[column].strip() for column in sorted(record))
    validated = JobCreate(
        team=record["team"].strip(),
        gpus=int(record["gpus"]),
        estimated_minutes=float(record["estimated_minutes"]),
        priority=record["priority"].strip(),
        idempotency_key="trace-" + hashlib.sha1(raw_identity.encode()).hexdigest()[:16],
    )
    actual_minutes = float(record["actual_minutes"])
    if actual_minutes <= 0:
        raise ValueError("actual_minutes must be positive")
    outcome = record["outcome"].strip()
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    return TraceRow(
        line=line,
        submitted_at=submitted_at,
        team=validated.team,
        gpus=validated.gpus,
        estimated_minutes=validated.estimated_minutes,
        actual_minutes=actual_minutes,
        priority=validated.priority.value,
        outcome=outcome,
        idempotency_key=validated.idempotency_key,
    )


def load_trace(path: Path) -> TraceLoad:
    result = TraceLoad()
    first_line_by_key: dict[str, int] = {}
    previous: datetime | None = None
    with open(path, newline="") as handle:
        # Line 1 is the header.
        for line, record in enumerate(csv.DictReader(handle), start=2):
            result.total_rows += 1
            try:
                row = parse_trace_row(line, record)
            except (ValidationError, ValueError, TypeError, AttributeError) as error:
                # Deliberate: one malformed row (bad value, or a short row with missing fields) is
                # reported and the rest of the week still replays.
                reason = "; ".join(e["msg"] for e in error.errors()) if isinstance(error, ValidationError) else str(error)
                result.rejected.append({"line": line, "reason": reason, "row": record})
                continue
            if not record["submitted_at"].strip().endswith("Z"):
                result.timezone_converted += 1
            if previous and row.submitted_at < previous:
                result.out_of_order += 1
            previous = row.submitted_at
            if row.idempotency_key in first_line_by_key:
                result.duplicates.append({"line": line, "duplicate_of_line": first_line_by_key[row.idempotency_key]})
            else:
                first_line_by_key[row.idempotency_key] = line
            result.rows.append(row)
    result.rows.sort(key=lambda r: (r.submitted_at, r.line))
    return result


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(percentile / 100 * len(ordered)) - 1, 0)]


def summarize_waits(waits: list[float]) -> dict:
    def rounded(value: float | None) -> float | None:
        return None if value is None else round(value, 2)

    return {
        "jobs": len(waits),
        "average_wait_minutes": rounded(sum(waits) / len(waits)) if waits else None,
        "p50_wait_minutes": rounded(nearest_rank_percentile(waits, 50)),
        "p90_wait_minutes": rounded(nearest_rank_percentile(waits, 90)),
        "p95_wait_minutes": rounded(nearest_rank_percentile(waits, 95)),
        "max_wait_minutes": rounded(max(waits, default=None)),
        "started_within_10_minutes": round(sum(1 for wait in waits if wait <= 10) / len(waits), 4) if waits else None,
    }


def count_jobs_sharing_a_node_with_another_team(allocations: list[Allocation], now: datetime) -> int:
    """Jobs whose run overlapped, on the same node, with a job of a different team."""
    by_node: dict[int, list[Allocation]] = defaultdict(list)
    for allocation in allocations:
        by_node[allocation.node_id].append(allocation)
    shared = set()
    for node_allocations in by_node.values():
        for first in node_allocations:
            for second in node_allocations:
                if (first.team != second.team and first.started_at < (second.ended_at or now)
                        and second.started_at < (first.ended_at or now)):
                    shared.add(first.job_id)
    return len(shared)


def collect_replay_metrics(broker: Broker) -> dict:
    jobs = broker.repo.list_jobs(limit=1_000_000)
    costs = broker.costs.build_cost_report()
    waits_by_team: dict[str, list[float]] = defaultdict(list)
    outcomes: dict[str, int] = defaultdict(int)
    for job in jobs:
        outcomes[job.status.value] += 1
        if job.started_at is not None:
            waits_by_team[job.team].append((job.started_at - job.submitted_at).total_seconds() / 60)

    teams = {}
    for team in sorted({job.team for job in jobs}):
        team_costs = costs["teams"].get(team, {"cost": 0.0, "gpu_hours": 0.0})
        teams[team] = {**summarize_waits(waits_by_team[team]), "cost": team_costs["cost"], "gpu_hours": team_costs["gpu_hours"]}

    return {
        "jobs_submitted": len(jobs),
        "job_outcomes": dict(sorted(outcomes.items())),
        "jobs_interrupted_by_reclamation": sum(1 for j in jobs if (j.failure_reason or "").startswith("interrupted")),
        "jobs_never_started": sum(1 for j in jobs if j.started_at is None),
        "jobs_sharing_a_node_with_another_team": count_jobs_sharing_a_node_with_another_team(
            list(broker.session.scalars(select(Allocation))), broker.clock.now()),
        "waits": summarize_waits([w for waits in waits_by_team.values() for w in waits]),
        "total_cost": costs["total_cost"],
        "idle_cost": costs["unallocated_idle_cost"],
        "total_gpu_hours": costs["total_gpu_hours"],
        "total_node_hours": costs["total_node_hours"],
        "gpu_utilization": costs["gpu_utilization"],
        "nodes_launched": costs["nodes"]["launched"],
        "node_launch_failures": costs["nodes"]["launch_failures"],
        "interruptible_nodes_launched": costs["nodes"]["interruptible_launched"],
        "cost_by_node_type": costs["nodes"]["cost_by_node_type"],
        "simulated_start": costs["window_start"].isoformat(),
        "simulated_end": broker.clock.now().isoformat(),
        "teams": teams,
    }


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_replay(trace: TraceLoad, policy: str) -> dict:
    """Replay the trace under one policy on an isolated in-memory database."""
    engine = create_database_engine("sqlite://")
    started = time.perf_counter()
    with create_session_factory(engine)() as session:
        broker = Broker(session, policy=policy, simulation_start=trace.rows[0].submitted_at)
        for row in trace.rows:
            broker.repo.add_event(row.submitted_at, JOB_SUBMIT, {
                "team": row.team, "gpus": row.gpus, "estimated_minutes": row.estimated_minutes,
                "actual_minutes": row.actual_minutes, "priority": row.priority,
                "outcome": OUTCOMES[row.outcome].value, "idempotency_key": row.idempotency_key,
            })
        session.commit()
        events = broker.run_until_idle()
        metrics = collect_replay_metrics(broker)
    engine.dispose()
    return {**metrics, "policy": policy, "events_processed": events,
            "wall_clock_seconds": round(time.perf_counter() - started, 2)}


def compare_policies(policies: tuple[str, ...] = POLICIES) -> dict:
    """Same trace, seed and provider settings for every policy."""
    trace = load_trace(settings.TRACE_PATH)
    results = {policy: run_replay(trace, policy) for policy in policies}
    table = [{"metric": m, **{p: results[p][m] for p in policies}} for m in _COMPARED_METRICS]
    table += [{"metric": m, **{p: results[p]["waits"][m] for p in policies}} for m in _COMPARED_WAITS]
    for team in results[policies[0]]["teams"]:
        for metric in ("p50_wait_minutes", "p95_wait_minutes"):
            table.append({"metric": f"{team}.{metric}", **{p: results[p]["teams"][team][metric] for p in policies}})
    return {
        "random_seed": settings.RANDOM_SEED,
        "node_slot_scarcity_fraction": settings.NODE_SLOT_SCARCITY_FRACTION,
        "data_quality": {
            "total_rows": trace.total_rows,
            "accepted_rows": len(trace.rows),
            "rejected_rows": trace.rejected,
            "duplicate_rows_collapsed_by_idempotency": trace.duplicates,
            "timezone_offsets_converted_to_utc": trace.timezone_converted,
            "out_of_order_rows_resorted": trace.out_of_order,
        },
        "policies": results,
        "comparison_table": table,
    }
