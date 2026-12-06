"""Queue ordering policies. They decide only the order jobs are considered in; placement is the
scheduler's.

TeamRoundRobinPolicy
    1. Jobs are grouped by effective priority: high, normal, low.
    2. Within a group, teams take turns, one job each per round. Teams are visited in order of their
       oldest waiting job, so the team that has waited longest goes first.
    3. Within a team, FIFO.
    Aging: a job moves up one class per PRIORITY_AGING_MINUTES waited, so low priority cannot starve.
    Stateless: the order is rebuilt from the database every pass, with no round-robin pointer to
    persist or corrupt.

GlobalFifoPolicy
    Submission order only, ignoring priority and team. The comparison baseline.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from datetime import datetime
from typing import Protocol

from app.broker.tables import Job, Priority

PRIORITY_RANK = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}


class QueuePolicy(Protocol):
    def order_queue(self, jobs: list[Job], now: datetime) -> list[Job]: ...


class GlobalFifoPolicy:
    def order_queue(self, jobs: list[Job], now: datetime) -> list[Job]:
        return sorted(jobs, key=lambda job: (job.submitted_at, job.id))


class TeamRoundRobinPolicy:
    def __init__(self, aging_minutes: float) -> None:
        self.aging_minutes = aging_minutes

    def effective_priority_rank(self, job: Job, now: datetime) -> int:
        rank = PRIORITY_RANK[job.priority]
        if self.aging_minutes > 0:
            rank -= int((now - job.submitted_at).total_seconds() / 60 // self.aging_minutes)
        return max(rank, 0)

    def order_queue(self, jobs: list[Job], now: datetime) -> list[Job]:
        by_rank: dict[int, list[Job]] = {}
        for job in sorted(jobs, key=lambda job: (job.submitted_at, job.id)):
            by_rank.setdefault(self.effective_priority_rank(job, now), []).append(job)

        ordered: list[Job] = []
        for rank in sorted(by_rank):
            # Already FIFO, so teams enter in order of their oldest job.
            team_queues: OrderedDict[str, deque[Job]] = OrderedDict()
            for job in by_rank[rank]:
                team_queues.setdefault(job.team, deque()).append(job)
            while team_queues:
                for team in list(team_queues):
                    ordered.append(team_queues[team].popleft())
                    if not team_queues[team]:
                        del team_queues[team]
        return ordered


def build_queue_policy(name: str, aging_minutes: float) -> QueuePolicy:
    if name == "global_fifo":
        return GlobalFifoPolicy()
    return TeamRoundRobinPolicy(aging_minutes)
