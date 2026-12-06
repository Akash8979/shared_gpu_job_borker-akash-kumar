"""Text normalization that keeps technical vocabulary.

1. Signal-line extraction: log lines starting with INFO / DEBUG / WARN, and lines repeated across
   many records (measured on the corpus itself), carry no error signal, so they are left out of the
   indexed text. If that would leave nothing, the whole log is used.
2. Normalization: CamelCase is split (OutOfMemoryError -> out of memory error), text is lowercased,
   long numeric IDs (4+ digits: step numbers, shard IDs, timings) are dropped. Short numbers that
   carry meaning (exit code 137, HTTP 401/403) and dotted names (libcudnn.so.8) are kept.
3. Concept expansion: a small hand-written map of failure concepts. When a trigger phrase appears, a
   concept token is appended, so "OOMKilled" and "CUDA out of memory" share a token. Triggers come
   from the failure-log vocabulary plus textbook synonyms (OOM / out of memory, disk full / no space
   left, preempted / reclaimed). Paraphrases seen only in the evaluation queries are deliberately
   NOT included: everyday wording is left to the semantic model, not fitted to the test set.
"""

from __future__ import annotations

import re
from collections import Counter

LOG_LEVEL_NOISE = re.compile(r"^\s*(info|debug|warn|warning|trace)\b", re.IGNORECASE)
CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z])")
LONG_NUMBER = re.compile(r"\b\d{4,}\b")
TOKEN_PATTERN = r"(?u)\b[a-z0-9][a-z0-9_.]*[a-z0-9]\b|\b[a-z0-9]\b"
SECRET_PATTERN = re.compile(r"(?i)(password=|bearer\s+|token=)\S+")

CONCEPTS: dict[str, tuple[str, ...]] = {
    "concept_gpu_oom": ("out of memory", "oom", "oomkilled", "137", "allocating tensor"),
    "concept_nccl_comm": ("nccl", "allreduce", "all-reduce", "communicator", "collective", "watchdog"),
    "concept_divergence": ("nan", "inf", "infinity", "divergence", "diverged", "gradient norm"),
    "concept_disk_full": ("no space left", "disk full", "disk usage", "enospc"),
    "concept_image_pull": ("image", "pull", "registry", "docker"),
    "concept_auth_token": ("token expired", "jwt", "access token", "auth error", "expired"),
    "concept_data_access": ("no such file", "file not found", "permission denied", "errno"),
    "concept_preemption": ("interruption", "interruptible", "termination notice", "reclaim", "preempted",
                           "preemption", "spot instance", "node marked lost"),
    "concept_driver_mismatch": ("driver", "libcudnn", "cudnn", "cublas", "undefined symbol", "requires cuda",
                                "shared object"),
}


def redact_secrets(text: str) -> str:
    return SECRET_PATTERN.sub(lambda m: m.group(1) + "[REDACTED]", text)


def build_line_signature(line: str) -> str:
    """A log line with its digits masked, so `epoch 3 started` and `epoch 40 started` match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_boilerplate_signatures(logs: list[str], max_document_fraction: float) -> set[str]:
    """Line signatures that appear in more than the given fraction of records."""
    counts: Counter[str] = Counter()
    for log in logs:
        counts.update({build_line_signature(line) for line in log.splitlines() if line.strip()})
    limit = max_document_fraction * len(logs)
    return {signature for signature, count in counts.items() if count > limit}


def extract_signal_lines(log: str, boilerplate: set[str]) -> str:
    lines = [line for line in log.splitlines() if line.strip()]
    signal = [l for l in lines if not LOG_LEVEL_NOISE.match(l) and build_line_signature(l) not in boilerplate]
    return "\n".join(signal or lines)


def normalize_text(text: str, expand_concepts: bool = True) -> str:
    text = LONG_NUMBER.sub(" ", CAMEL_CASE.sub(" ", text).lower())
    if not expand_concepts:
        return text
    # A trigger matches as a whole phrase: "inf" must not fire inside "info".
    concepts = [
        concept for concept, triggers in CONCEPTS.items()
        if any(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text) for t in triggers)
    ]
    return " ".join([text, *concepts])
