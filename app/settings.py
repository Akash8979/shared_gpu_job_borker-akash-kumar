"""Service configuration. Environment only: every value can be overridden with BROKER_<NAME>.

Callers read these as `settings.NAME` at call time — never `from app.settings import NAME` — so a
test can override one with `monkeypatch.setattr(settings, "NAME", value)`. Values that differ per
run (the scheduling policy and start time of a replay) are passed to Broker explicitly instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class NodeType:
    name: str
    gpu_capacity: int
    hourly_price: float


# shared_gpu_job_broker/: data/ and reports/ resolve against this, not the working directory.
SERVICE_ROOT = Path(__file__).resolve().parents[1]

LOG_LEVEL = os.getenv("BROKER_LOG_LEVEL", "INFO")

# The single source of truth. Everything needed to recover after a restart is stored here.
DATABASE_URL = os.getenv("BROKER_DATABASE_URL", f"sqlite:///{SERVICE_ROOT / 'broker.db'}")

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

# Where a fresh database's clock starts. A restored database keeps its own time.
SIMULATION_START = datetime.fromisoformat(os.getenv("BROKER_SIMULATION_START", "2025-03-03T00:00:00"))
# Seeds every provider draw, so traces and tests replay identically.
RANDOM_SEED = int(os.getenv("BROKER_RANDOM_SEED", "42"))

# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

# "team_round_robin" (priority classes, round-robin across teams, FIFO within a team) or "global_fifo".
SCHEDULING_POLICY = os.getenv("BROKER_SCHEDULING_POLICY", "team_round_robin")
# A queued job moves up one priority class per this many minutes waited; 0 disables aging.
PRIORITY_AGING_MINUTES = float(os.getenv("BROKER_PRIORITY_AGING_MINUTES", "120"))
IDLE_TIMEOUT_MINUTES = float(os.getenv("BROKER_IDLE_TIMEOUT_MINUTES", "10"))
# After CapacityUnavailable, launches pause for base * 2^(attempts-1) minutes, capped.
RETRY_BACKOFF_BASE_MINUTES = float(os.getenv("BROKER_RETRY_BACKOFF_BASE_MINUTES", "1"))
RETRY_BACKOFF_MAX_MINUTES = float(os.getenv("BROKER_RETRY_BACKOFF_MAX_MINUTES", "32"))
# Once alive nodes reach this fraction of MAX_ALIVE_NODES, new launches use the largest node type:
# the provider caps nodes, not GPUs, so a small node would waste a scarce slot.
NODE_SLOT_SCARCITY_FRACTION = float(os.getenv("BROKER_NODE_SLOT_SCARCITY_FRACTION", "0.7"))

# ---------------------------------------------------------------------------
# Fake provider
# ---------------------------------------------------------------------------

NODE_TYPES = (
    NodeType(name="gpu-s", gpu_capacity=1, hourly_price=1.00),
    NodeType(name="gpu-m", gpu_capacity=4, hourly_price=4.50),
    NodeType(name="gpu-l", gpu_capacity=8, hourly_price=8.50),
)
MAX_ALIVE_NODES = int(os.getenv("BROKER_MAX_ALIVE_NODES", "10"))
STARTUP_MIN_MINUTES = float(os.getenv("BROKER_STARTUP_MIN_MINUTES", "4"))
STARTUP_MAX_MINUTES = float(os.getenv("BROKER_STARTUP_MAX_MINUTES", "8"))
LAUNCH_FAILURE_PROBABILITY = float(os.getenv("BROKER_LAUNCH_FAILURE_PROBABILITY", "0.03"))
LAUNCH_FAILURE_REPORT_MINUTES = float(os.getenv("BROKER_LAUNCH_FAILURE_REPORT_MINUTES", "15"))
MINIMUM_BILLING_MINUTES = float(os.getenv("BROKER_MINIMUM_BILLING_MINUTES", "10"))
# Each launch outside a burst opens one with this probability; every launch inside it is refused.
CAPACITY_BURST_PROBABILITY = float(os.getenv("BROKER_CAPACITY_BURST_PROBABILITY", "0.02"))
CAPACITY_BURST_MIN_MINUTES = float(os.getenv("BROKER_CAPACITY_BURST_MIN_MINUTES", "10"))
CAPACITY_BURST_MAX_MINUTES = float(os.getenv("BROKER_CAPACITY_BURST_MAX_MINUTES", "45"))

# Interruptible nodes: low-priority jobs only, at a fraction of the price, reclaimed with notice.
INTERRUPTIBLE_ENABLED = os.getenv("BROKER_INTERRUPTIBLE_ENABLED", "true").lower() == "true"
INTERRUPTIBLE_PRICE_FACTOR = float(os.getenv("BROKER_INTERRUPTIBLE_PRICE_FACTOR", "0.35"))
# Exponential reclamation hazard: about one reclamation per 20 node-hours.
INTERRUPTIBLE_RECLAIM_RATE_PER_HOUR = float(os.getenv("BROKER_INTERRUPTIBLE_RECLAIM_RATE_PER_HOUR", "0.05"))
INTERRUPTIBLE_NOTICE_MINUTES = float(os.getenv("BROKER_INTERRUPTIBLE_NOTICE_MINUTES", "2"))

# ---------------------------------------------------------------------------
# Data and retrieval
# ---------------------------------------------------------------------------

TRACE_PATH = Path(os.getenv("BROKER_TRACE_PATH", str(SERVICE_ROOT / "data" / "01a_trace.csv")))
FAILURE_LOGS_PATH = Path(os.getenv("BROKER_FAILURE_LOGS_PATH", str(SERVICE_ROOT / "data" / "01b_failure_logs.jsonl")))
RETRIEVAL_QUERIES_PATH = Path(os.getenv("BROKER_RETRIEVAL_QUERIES_PATH",
                                        str(SERVICE_ROOT / "data" / "01c_retrieval_queries.jsonl")))
REPORTS_DIR = SERVICE_ROOT / "reports"

# "word", "char", "semantic" or "hybrid". The hybrid weights were chosen by leave-one-out
# cross-validation over the labelled queries (reports/retrieval_evaluation.json).
RETRIEVAL_STRATEGY = os.getenv("BROKER_RETRIEVAL_STRATEGY", "hybrid")
RETRIEVAL_WORD_WEIGHT = float(os.getenv("BROKER_RETRIEVAL_WORD_WEIGHT", "0.0"))
RETRIEVAL_CHAR_WEIGHT = float(os.getenv("BROKER_RETRIEVAL_CHAR_WEIGHT", "0.75"))
RETRIEVAL_SEMANTIC_WEIGHT = float(os.getenv("BROKER_RETRIEVAL_SEMANTIC_WEIGHT", "0.25"))
RETRIEVAL_EMBEDDING_MODEL = os.getenv("BROKER_RETRIEVAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RETRIEVAL_MAX_TOP_K = int(os.getenv("BROKER_RETRIEVAL_MAX_TOP_K", "20"))
# A best match below this is "no similar past failure" (off-topic queries scored <= 0.17, in-domain >= 0.27).
RETRIEVAL_LOW_CONFIDENCE_SCORE = float(os.getenv("BROKER_RETRIEVAL_LOW_CONFIDENCE_SCORE", "0.2"))
# An answer is flagged ambiguous when the runner-up resolution has this fraction of the winner's support.
RETRIEVAL_AMBIGUITY_RATIO = float(os.getenv("BROKER_RETRIEVAL_AMBIGUITY_RATIO", "0.8"))
