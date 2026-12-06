# Shared GPU Job Broker

A centralized GPU job scheduler for Northwind Labs.
- ML teams submit GPU jobs over HTTP.
- The broker queues them fairly and places them on simulated cloud nodes with Best Fit.
- It launches and reaps nodes against a fake provider that has delays, failures, capacity bursts and interruptible capacity.
- It attributes every dollar of the provider bill to a team or to "unallocated".
- It survives restarts using SQLite alone.

Two further features run on the same code:
- **Trace replay** runs a synthetic week through the real broker, using simulated time, in about 4 seconds per policy.
- **Retrieval over past failures**: `POST /retrieval/search` takes a failed job's log or a free-text question and returns the most similar past failures with their resolutions. An offline grounded generator (no LLM) is evaluated in the report but not exposed as an endpoint.

Everything runs locally. There are no cloud calls, no API keys and no `sleep`.

---

## Contents
1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Data files: what was found and how it is handled](#data-files)
4. [Database design](#database-design)
5. [Simulated clock and event engine](#simulated-clock-and-event-engine)
6. [Fake cloud provider](#fake-cloud-provider)
7. [Scheduling algorithm and fairness](#scheduling)
8. [Idle reaper](#idle-reaper)
9. [Cost accounting](#cost-accounting)
10. [Interruptible nodes](#interruptible-nodes)
11. [Restart recovery](#restart-recovery)
12. [RAG retrieval](#rag-retrieval)
13. [Trace replay results and policy comparison](#trace-replay-results)
14. [What the people around the service asked for](#what-the-people-around-the-service-asked-for)
15. [API reference](#api-reference)
16. [Testing](#testing)
17. [Assumptions and trade-offs](#assumptions-and-trade-offs)
18. [Known limitations and future work](#known-limitations-and-future-work)
19. [Time and scope](#time-and-scope)
20. [AI tools used](#ai-tools-used)

---

## Quick start

### With Docker (nothing else to install)

```bash
docker compose up --build            # API and Swagger UI at http://localhost:8000/docs
```
The database is kept in the `broker-state` volume, so stopping and starting again keeps jobs, nodes and the simulated clock. `docker compose down -v` deletes it and starts fresh.

```bash
docker build -t gpu-job-broker .
docker run --rm gpu-job-broker pytest -q                                              # run the tests
docker run --rm -v "$PWD/reports-docker:/app/reports" gpu-job-broker python scripts/run_replay.py         # regenerate reports
docker run --rm -v "$PWD/reports-docker:/app/reports" gpu-job-broker python scripts/run_retrieval_eval.py
```
The image leaves out the optional embeddings, so retrieval uses char n-gram TF-IDF (P@3 0.926, P@5 0.878; see below). In a report regenerated there, the strategies that need embeddings show `"skipped"`, which is why the commands write to `reports-docker/` instead of over the committed `reports/`.

### With a local Python

Requires Python 3.10 or later. Tested from a clean clone on 3.10 and 3.14: install takes under a minute, and the tests run in about 2 seconds.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the API (Swagger UI at http://127.0.0.1:8000/docs)
.venv/bin/uvicorn app.main:create_app --factory --reload

# Run the tests
.venv/bin/pytest -q

# Regenerate the reports from the real data
.venv/bin/python scripts/run_replay.py          # -> reports/replay_results.json
.venv/bin/python scripts/run_retrieval_eval.py  # -> reports/retrieval_evaluation.json
```

Semantic embeddings are an optional extra, kept out of `requirements.txt` so a clean install and test run stays fast:
```bash
.venv/bin/pip install -r requirements-embeddings.txt
```
- It installs `sentence-transformers` (and torch). Its first use downloads `all-MiniLM-L6-v2`, about 90 MB. After that it works offline; set `HF_HUB_OFFLINE=1` to avoid checks against the model hub.
- Without it, retrieval logs a warning and uses char n-gram TF-IDF only: P@3 0.926, P@5 0.878, against 0.963 / 0.956 for the configured hybrid. The tests never need it.

Configuration lives in [app/settings.py](app/settings.py) as plain constants. Each one is read from its `BROKER_<NAME>` environment variable at startup; see [.env.example](.env.example).

---

## Architecture

Code layout (one folder per layer; each module's docstring says what it holds and what it does not):

```
app/
  main.py        create_app(): engine and session factory on app.state, routers included
  settings.py    every tunable constant, read from a BROKER_<NAME> environment variable
  database.py    engine (SQLite) and session factory
  routes/        URL → view mapping only (router.add_api_route), no handler code
  views/         HTTP handlers: dependencies in, service call, domain errors → HTTPException
  services/      request work: domain objects → response models
  models/        Pydantic request and response shapes only
  broker/        the job broker domain (below)
  retrieval/     ingestion → preprocessing → retriever → generator → evaluator
scripts/         run_replay.py, run_retrieval_eval.py (write reports/*.json)
tests/           pytest; settings are overridden with monkeypatch on app.settings
```

Inside the broker domain:

```
HTTP  routes → views → services
        │
        ▼
Broker  (broker/broker.py) ─ composition root for one DB session; translates events into state changes
  ├── SimulatedClock        broker/clock.py        time stored in sim_state
  ├── EventEngine           broker/events.py       merges provider + broker events chronologically
  ├── FakeCloudProvider     broker/provider.py     own tables; launch/terminate/process_events
  ├── Scheduler             broker/scheduler.py    the pass: place queued jobs, launch for the rest, retry/backoff
  │     └── QueuePolicy     broker/fairness.py     order of consideration (round-robin / FIFO)
  ├── NodeManager           broker/nodes.py        all node logic: free capacity, Best Fit, node type,
  │                                                launch, provider events, terminate, idle reaping
  ├── JobLifecycle          broker/lifecycle.py    the only place job status changes
  └── CostAccountingService broker/costs.py
        │
        ▼
SQLite via SQLAlchemy (broker/tables.py, broker/repository.py) ─ the single source of truth

Replay   broker/replay.py   runs the same Broker on an isolated in-memory DB per policy
```

Key principles:
- **The database is the state.** Services hold no important state in Python dictionaries. Every scheduling pass reads queued jobs, nodes and open allocations from SQLite.
- **One code path.** The API, the tests and the trace replay all drive the same `Broker`. Replay is not a separate model of the system.
- **Dependency injection.** `create_app()` builds the engine from `settings.DATABASE_URL` and puts it on `app.state`. Each request gets its own session and `Broker`. Code reads `settings.NAME` at call time, so tests override a value with `monkeypatch.setattr(settings, ...)`, for example an in-memory DB or a deterministic provider.
- **Separation.** The provider knows nothing about jobs. Fairness decides only the order in which jobs are considered; placement only picks nodes.

---

## Data files

The real files were inspected before any design work.

### `data/01a_trace.csv`: 494 rows
Columns: `submitted_at, team, gpus, estimated_minutes, actual_minutes, priority, outcome`.

| Property | Value |
|---|---|
| Time span | 2025-03-03 01:57Z → 2025-03-09 16:33Z |
| Teams | vision 264, nlp 85, forecast 64, speech 56, platform 25 |
| Priority | normal 324, low 89, high 81 |
| Outcome | succeeded 445, failed 31, cancelled 18 |
| Missing fields | none |

| Anomaly found | Count | Handling (nothing is discarded silently; all are in the report's `data_quality`) |
|---|---|---|
| Mixed time zones (`Z`, `+01:00`, `-07:00`) | 15 | Converted to UTC |
| Rows out of order (also after UTC conversion) | 15 | Sorted by UTC time, with the CSV line number as tie-breaker |
| Invalid GPU count: `3` on line 88, `16` on line 393 | 2 | Rejected by **the same Pydantic validation as `POST /jobs`**, and listed with the reason |
| Exact duplicate rows, identical in every field including the random-looking `actual_minutes` | 13 | Treated as client retries. Each row gets an idempotency key that is a hash of the row, so the broker's own idempotency logic collapses them |
| Extreme `actual_minutes` (up to 2880 against an estimate of 60) | 8 above 600 | Kept. The scheduler only sees `estimated_minutes`; the simulator ends the job at `actual_minutes` |

`failed` and `cancelled` rows are submitted like any other job.
- They queue, run and are billed.
- They end at **start + actual_minutes** with that outcome.
- So they count toward wait time, GPU-hours and cost.

### `data/01b_failure_logs.jsonl`: 59 records
- Fields: `id, team, log, resolution`. IDs are unique: F001–F054, F900, F901, F910–F912.
- There are 9 failure groups of 6 records each, plus distractors:
  - F900 and F901 have the same log text but different resolutions.
  - **F910–F912 have an empty `resolution`**. They are out-of-memory records and are expected answers for Q05 and Q19.
- Logs are multi-line. The real error line is surrounded by boilerplate (`INFO epoch N started`, `DEBUG heartbeat ok`, `WARN deprecated flag --use_fp16`, ...).
- Some logs contain secret-like lines (`service_password=...`, `authorization: bearer ...`).

### `data/01c_retrieval_queries.jsonl`: 24 queries
- Fields: `qid, query, expected_ids`.
- 18 queries have 6 or 9 expected IDs.
- **6 have none** (Q03, Q11, Q12, Q16, Q17, Q23), and are off topic ("how do I reset my account password"). They are excluded from the Precision averages, as the assignment specifies.

---

## Database design

| Table | Purpose | Notable constraints and indexes |
|---|---|---|
| `jobs` | Every job and its lifecycle timestamps. Also `simulated_runtime_minutes` and `simulated_outcome`, which are simulator ground truth the scheduler never reads | `idempotency_key` UNIQUE; index on `(status, submitted_at)`; index on `team` |
| `nodes` | The broker's view of each node: type, capacity, price, state, `launched_at`, `ready_at`, `terminated_at`, `idle_since`, `launch_failure_time` | `provider_id` UNIQUE; index on `state` |
| `allocations` | Which job holds how many GPUs on which node, and when. `ended_at IS NULL` means it is running | `job_id` UNIQUE; index on `(node_id, ended_at)` |
| `cost_events` | Audit record of each node's whole-life bill: total, team share and idle share, written when billing stops | index on `node_id` |
| `idempotency_records` | Client key → job | `client_key` UNIQUE |
| `sim_state` | One row: simulated `current_time`, `launch_attempts`, `launch_backoff_until` | |
| `sim_events` | Persisted broker events: `JOB_SUBMIT`, `JOB_FINISH`, `RETRY_LAUNCH`, `IDLE_CHECK` | index on `(processed, due_at)` |
| `provider_nodes`, `provider_state` | The fake provider's own state: pending transitions, reclaim times, launch counter, capacity-burst window | |

Transactions:
- Each API request is one transaction; it commits only if the handler succeeds.
- The event engine commits after **each** event, so a crash never half-applies an event.
- Job insertion runs inside a SAVEPOINT. If two requests race with the same idempotency key, the UNIQUE constraint rejects the second insert and the original job is returned.

---

## Simulated clock and event engine

- `SimulatedClock` stores time in `sim_state`. It only moves forward, and only when `POST /simulation/advance` or the replay asks it to.
- `EventEngine` repeatedly takes the earliest due event from two sources:
  1. The provider's due transitions: node ready, launch failed, reclaim notice, reclaimed, capacity recovered.
  2. The broker's persisted `sim_events`.
- After **every** event it reconciles: one scheduling pass, then the idle reaper.

**Order of events at the same timestamp** ([events.py](app/broker/events.py)):
1. Provider events: capacity changes become known first.
2. `JOB_FINISH`: frees GPUs before new work is placed.
3. `JOB_SUBMIT`
4. `RETRY_LAUNCH`
5. `IDLE_CHECK`: last, so a node that would receive work at this instant is not reaped.

Ties within a type are broken by event id, which is insertion order. A whole week, about 1,280 events, replays in about 4 seconds.

---

## Fake cloud provider

[broker/provider.py](app/broker/provider.py) implements `launch_node`, `terminate_node`, `get_node`, `list_nodes`, `advance_time` and `process_events`.

| Rule | Implementation |
|---|---|
| gpu-s 1 GPU $1.00 · gpu-m 4 GPUs $4.50 · gpu-l 8 GPUs $8.50 | Taken from settings |
| At most 10 nodes alive | `NodeLimitExceeded`. PROVISIONING, READY and TERMINATING all count as alive |
| **Accepting a launch is not the same as the node being ready** | `launch_node` returns at once with **PROVISIONING**. READY arrives later as an event |
| Startup takes 4–8 minutes | Uniform draw |
| About 3% of launches fail, reported after 15 minutes | Decided at launch time, applied as an event |
| Billed from the launch request, per second, 10-minute minimum | `launch_requested_at` is copied to `nodes.launched_at` |
| CapacityUnavailable in bursts | Each launch has a 2% chance (configurable) of opening a 10–45 minute window. Every launch inside the window raises `CapacityUnavailable`. A `CAPACITY_RECOVERED` event closes it |
| Interruptible nodes: 35% of the price, 2-minute notice, about 5% of node-hours lost | Reclamation hazard of 0.05 per hour, drawn as exponential time-to-reclaim. A notice event (node becomes TERMINATING), then reclamation 2 minutes later |

Node states: `PROVISIONING → READY → (TERMINATING) → TERMINATED`, or `PROVISIONING → FAILED`.

**Determinism.**
- Each random draw uses `Random(f"{seed}:{launch_sequence}:{purpose}")`. There is no stateful random generator.
- The launch counter is persisted, so the n-th launch always gets the same outcome, including after a restart.
- Tests use fixed seeds and a deterministic 5-minute startup.

---

## Scheduling

[broker/scheduler.py](app/broker/scheduler.py) runs the pass; the node decisions it asks for (free capacity, Best Fit, node type, launch) are in [broker/nodes.py](app/broker/nodes.py). Each pass does:

1. **Job selection.** The fairness policy orders the queued jobs (see below).
2. **Node selection, Best Fit.** The READY node with the *smallest* free GPU count that still fits the job. Free GPUs = capacity − open allocations, recomputed from the DB on every pass, so a node can never be over-allocated.
   - Example: a 2-GPU job with nodes having 2, 4 and 8 GPUs free goes to the node with 2.
3. **Wait for capacity that is already coming.** If a PROVISIONING node will have room, the job waits for it. This stops duplicate launches for the same waiting work.
4. **Launch.** Otherwise launch the cheapest node type that fits (1 GPU → gpu-s, 2 or 4 → gpu-m, 8 → gpu-l). The scheduler sizes up to cover other unplaced jobs in the same pass.
   - **Node-slot scarcity rule.** The provider limits the number of *nodes*, not GPUs. Once 70% of the node slots are used, new launches use gpu-l, because a 1-GPU node would waste a scarce slot. This was added after the replay showed a burst of 158 one-GPU jobs filling the 10 slots with gpu-s nodes. The measured trade-off is in [the results](#node-slot-scarcity-sensitivity).
5. **Retry handling.** On `CapacityUnavailable`:
   - Back off for `base · 2^(attempts−1)` minutes, capped at 32, and store it in `sim_state`.
   - Schedule one `RETRY_LAUNCH` wake-up.
   - Placement onto existing nodes continues during the backoff. Only launches pause.
   - A successful launch, or `CAPACITY_RECOVERED`, resets the backoff.
   - This keeps retries bounded and avoids runaway loops during a burst.
6. **Lifecycle.** Starting a job creates an `Allocation`, sets RUNNING, clears the node's `idle_since`, and schedules `JOB_FINISH`.

A failed launch never fails a job. The node is marked FAILED with `launch_failure_time` and a cost event, the job stays QUEUED, and the next pass launches a replacement.

### Fairness policy

[broker/fairness.py](app/broker/fairness.py). `TeamRoundRobinPolicy` is the default:
- **Priority classes first:** high, then normal, then low.
- **Round-robin across teams within a class:** one job per team per round. Teams are visited in order of their oldest waiting job.
- **FIFO within a team and class.**
- **Aging:** a job moves up one class for every 120 minutes it waits (configurable; 0 disables it), so low-priority work cannot starve forever.
- The policy is **stateless**: the order is rebuilt from the DB on every pass, so there is no round-robin pointer to persist or corrupt.

`GlobalFifoPolicy` (`BROKER_SCHEDULING_POLICY=global_fifo`) orders by submission time only. It is the comparison baseline.

**Why the scheduling is non-preemptive.** High priority affects only the *order* in which queued jobs are considered; running jobs are never stopped.
- Preemption would need checkpoint/resume support from jobs, which we cannot assume.
- It would waste the GPU time already spent on the evicted job, which is paid for.
- It would make cost attribution and the job state machine harder: a job could go RUNNING → QUEUED → RUNNING.
- Jobs here are minutes to hours long, so waiting for capacity costs much less than discarding work.

---

## Idle reaper

`reap_idle_nodes` in [broker/nodes.py](app/broker/nodes.py). A READY node with no open allocations gets `idle_since` set. It is terminated at
`max(idle_since + idle_timeout (10 min), launched_at + minimum billing (10 min))`.
- The minimum is billed anyway, so terminating earlier saves nothing and throws away paid-for capacity.
- PROVISIONING nodes, nodes with running jobs, and nodes that are already TERMINATING, TERMINATED or FAILED are never touched. Termination is idempotent.
- Each idle node gets one `IDLE_CHECK` wake-up event at its due time.

---

## Cost accounting

[broker/costs.py](app/broker/costs.py). Costs are computed from **time intervals** for any window `[start, end)`.

- **Node bill:** `[launched_at, max(end, launched_at + 10 min))` × hourly_price / 3600 per second. `end` is `terminated_at`, `launch_failure_time`, or now for a live node. This includes provisioning time, idle time and the minimum-billing tail.
- **Attribution by GPU share:** a job holding `g` of a node's `C` GPUs pays `g/C` of the node price for each second it runs. Whatever is not allocated goes to **unallocated/idle**.
  - Example: a gpu-l at $8.50/h with team A on 4 GPUs and team B on 2 → A $4.25/h, B $2.125/h, idle $2.125/h. This is a test case.
  - A completely idle node goes 100% to unallocated.
- **GPU-hours** = requested GPUs × hours actually running. Only execution time counts.
- **Window boundaries:** every interval is clipped to the window, so nodes and jobs that cross the window edges are counted proportionally.
- **Reconciliation:** by construction, Σ team cost + unallocated = total provider bill, for any window. A test checks this, and also checks the total against an independent per-node recomputation.
- Cost comes from node lifetimes, not from completed jobs.

`GET /costs?start=&end=` returns:
- total cost, per-team cost and GPU-hours, unallocated/idle cost;
- total GPU-hours, node-hours and GPU utilization (allocated ÷ billed GPU-hours);
- nodes launched, launch failures, interruptible launches, and cost by node type.

---

## Interruptible nodes

Implemented and tested.
- Low-priority jobs launch interruptible nodes at 35% of the price, and prefer them during placement. Normal and high jobs **never** run on interruptible nodes.
- On the reclaim notice the node becomes TERMINATING, so no new work is placed there.
- On reclamation, the jobs running there are marked **FAILED** with `failure_reason = "interrupted: interruptible node reclaimed by provider"`. Their allocations are closed and billing stops at the provider's termination time.
- Interrupted jobs are not retried automatically; the submitter resubmits.
  - This keeps the state machine simple: there is no FAILED → QUEUED transition.
  - It is honest about lost work: the replay reports `jobs_interrupted_by_reclamation`.
  - Automatic requeue would be a small change in `handle_provider_event`.

---

## Restart recovery

All state lives in SQLite: jobs, nodes, provider nodes with their pending transitions, allocations, pending events, the clock, the backoff, the provider's launch counter and capacity window, cost events and idempotency records. On startup `create_app` simply opens the DB:
- The clock resumes from `sim_state.current_time`.
- Provider transitions that were due (a node still booting) fire at their original times.
- Running jobs keep their allocations and their persisted `JOB_FINISH` events.
- Billing continues from the original `launched_at`.
- **Nothing is relaunched at startup.** The first scheduling pass sees the PROVISIONING and READY nodes and their open allocations, so no duplicate jobs or nodes appear.

Tested in [tests/test_restart.py](tests/test_restart.py), which disposes the engine and rebuilds on the same file. The API was also checked manually: start uvicorn, submit, advance, kill, restart, and the job, queue and nodes matched.

---

## RAG retrieval

### Pipeline
1. **Ingestion** ([ingestion.py](app/retrieval/ingestion.py)):
   - Pydantic validation; original IDs are kept.
   - Malformed lines and duplicate IDs are collected, never dropped silently.
   - An empty or whitespace `resolution` becomes `None`. Resolutions are **never invented**.
2. **Preprocessing** ([preprocessing.py](app/retrieval/preprocessing.py)):
   - *Signal-line extraction:* drop `INFO`, `DEBUG` and `WARN` lines, and lines that appear in more than 10% of records (measured on the corpus). This removes boilerplate and the `bearer`/`password` debug lines that would otherwise match "token expired" queries.
   - *Normalization that keeps technical vocabulary:* split CamelCase (`OutOfMemoryError` → `out of memory error`) and lowercase. Keep `libcudnn.so.8`, `torch.cuda`, `137`, `401`. Drop only numbers of 4 or more digits (step numbers, shard IDs, millisecond timings).
   - *Concept expansion:* a small map of failure concepts such as OOM, NCCL/collective, NaN/divergence, disk full, image pull, expired token, data access, preemption and driver mismatch. A trigger phrase appends a concept token.
     - Triggers come from the **log vocabulary plus textbook synonyms**.
     - My first version also contained phrases I had seen in the evaluation queries ("taken back", "vanished", "blew up"). That is test leakage, so I removed them. Bridging everyday wording is the semantic model's job.
   - Returned logs have secrets redacted (`service_password=[REDACTED]`).
3. **Retrievers** ([retriever.py](app/retrieval/retriever.py)), all using cosine similarity:
   - word TF-IDF (unigrams and bigrams);
   - character n-gram TF-IDF (`char_wb`, 3–5);
   - semantic embeddings (`all-MiniLM-L6-v2`);
   - **hybrid**: a weighted sum of the raw cosines. Scores are not min-max normalized per query, so they stay comparable across queries.
   - Results are unique by ID and ordered by score, with ID as tie-breaker.
4. **Grounded generation** ([generator.py](app/retrieval/generator.py)) is the "G" in RAG, done without an LLM. It runs only in the offline evaluation (`scripts/run_retrieval_eval.py`). The exercise asks for similar failures and their resolutions, which `/retrieval/search` already returns, so there is no answer endpoint:
   - Retrieve the top-k matches. If even the best is below 0.2, answer `no_confident_match` and abstain.
   - Only matches at or above 0.2 count as evidence. Group them by recorded resolution. A resolution's support is the sum of its members' similarity scores, so a fix shared by several close matches beats one held by a single record.
   - Recommend the best-supported resolution and cite its failure IDs. `confidence` is its share of the total support. Other resolutions are listed as alternatives.
   - Set `ambiguous: true` when the runner-up has at least 80% of the winner's support. The F900/F901 case is an example: identical logs, two different fixes.
   - Matches with an empty resolution are listed under `unresolved_source_ids`. If none of the evidence has a resolution, the status is `no_resolution_recorded`.
   - The answer text is assembled only from the retrieved records, so it cannot state a fix that is not in the history.
   - Why no LLM: the assignment rules out paid or external LLM services. A template over retrieved evidence is deterministic, testable and cannot hallucinate. A local LLM could later be added to reword the same grounded answer (see future work).
5. **Evaluation** ([evaluator.py](app/retrieval/evaluator.py)) is kept separate:
   - The index is built from logs only.
   - `expected_ids` are read only after retrieval, to score the results.
   - Weight tuning is offline and reported both in-sample and with leave-one-out cross-validation.

### Results (from `reports/retrieval_evaluation.json`)
Precision is averaged over the 18 queries that have expected IDs.

| Strategy | P@3 | P@5 |
|---|---|---|
| Word TF-IDF | 0.759 | 0.711 |
| Char n-gram TF-IDF | 0.926 | 0.878 |
| Semantic embeddings only | 0.815 | 0.733 |
| Hybrid, word + char equal | 0.870 | 0.822 |
| Hybrid, all three equal (untuned) | 0.870 | 0.844 |
| **Hybrid, configured: char 0.75 + semantic 0.25** | **0.963** | **0.956** |
| ↳ same, **leave-one-out** (weights chosen without the held-out query) | **0.963** | **0.956** |

- **Best strategy:** hybrid, char n-grams 0.75 + semantic 0.25.
  - Leave-one-out chose these same weights in all 18 folds, so the result is stable.
  - Still, it was tuned on 18 queries. Treat 0.96 as optimistic, and the untuned 0.84 as the floor for unseen data.
- **Ablation, without concept expansion:**

  | Strategy | P@3 | P@5 |
  |---|---|---|
  | Word | 0.648 | 0.556 |
  | Char | 0.667 | 0.578 |
  | Word + char | 0.741 | 0.622 |

  The leakage-free concept map is the largest single improvement for the lexical methods.
- **Where each method fails:**
  - Lexical methods miss paraphrases: Q02 "loss turned to NaN", Q21 "gradients infinite", Q09 "hangs then times out in all-reduce".
  - Embeddings miss jargon: Q01 "rank aborted communicator", Q20 "driver too old for CUDA", Q22 "libcudnn missing".
  - The hybrid covers both. This is the main argument for it.
- **Remaining weak queries with the configured hybrid:**
  - Q13 "dataset file missing at startup": P@3 0.33, P@5 0.6. "Missing" pulls in the "after loading dataset shard" OOM records.
  - Q07 "cannot read the training data, permission problem": P@5 0.6.
- **Off-topic queries:** the best score is ≤ 0.165 for all 6, against ≥ 0.275 for in-domain queries. So `/retrieval/search` returns `low_confidence: true` below 0.2, which honestly signals "no similar past failure".
- **End-to-end answers** (`grounded_answers` in the report):
  - **Resolution accuracy: 18/18 (1.00)**. For every labelled query, the recommended resolution equals the most common recorded resolution among its expected records.
  - **Abstention: 6/6 (1.00)**. Every off-topic query got `no_confident_match`.
  - Only Q07 had split evidence, with confidence 0.74, and it was still correct.
  - Caveat: the 0.2 threshold was chosen from these same queries, and with the lexical-only hybrid the scores are scaled differently, so it drops to 0.78 / 0.83. Re-check the threshold whenever the weights change.
- **Missing resolutions:** F910–F912 come back with `resolution: null`, `resolution_recorded: false` and the note *"No resolution was recorded for this failure."*

---

## Trace replay results

The command is `scripts/run_replay.py`.
- Each policy runs on its **own in-memory DB** with the same trace, seed (42) and provider settings.
- The live broker DB is never touched.
- About 4 seconds of wall-clock time per policy-week (about 1,280 events).

**Percentiles** use the nearest-rank method: the value at rank `ceil(p/100 × n)` of the sorted waits. Wait = `started_at − submitted_at`, in minutes, over every job, including failed and cancelled ones. All 479 jobs started.

Jobs: 494 rows → 492 valid → **479 jobs** after the 13 duplicates were collapsed.

### Policy comparison (`reports/replay_results.json`)

| Metric | A: Team round-robin + priority | B: Global FIFO |
|---|---|---|
| Total infrastructure cost | **$2,812.51** | $2,804.69 |
| Idle / unallocated cost | **$715.92** | $755.30 |
| Total GPU-hours (productive) | 2,073.27 | 2,073.42 |
| GPU utilization (allocated ÷ billed) | **74.3%** | 71.8% |
| Nodes launched | **129** | 138 |
| Node launch failures | 4 | 4 |
| Interruptible nodes launched | 26 | 30 |
| Jobs interrupted by reclamation | 4 | 6 |
| Job outcomes (S / F / C) | 428 / 34 / 17 | 426 / 36 / 17 |
| Average wait | 18.59 min | 18.72 min |
| P50 wait | 5.58 | 5.57 |
| P90 wait | 67.68 | 67.68 |
| P95 wait | 76.70 | 75.77 |
| Max wait | 92.03 | 91.03 |
| Jobs started within 10 minutes | 66.4% | 66.4% |
| Jobs that shared a node with another team | 143 (29.9%) | 143 (29.9%) |

Per-team waits in minutes (P50 / P95):

| Team (jobs) | Round-robin | FIFO |
|---|---|---|
| forecast (64) | 0.0 / 13.65 | 0.0 / 6.97 |
| nlp (80) | 2.0 / **10.83** | 3.12 / 16.0 |
| platform (24) | 0.0 / **26.6** | 0.0 / 50.0 |
| speech (56) | 5.17 / **15.11** | 5.35 / 22.44 |
| vision (255) | 24.17 / 82.64 | 24.17 / 81.55 |

The failed count of 34 is the trace's 30 unique `failed` rows plus 4 jobs interrupted by reclamation.

**Interpretation and trade-offs:**
- **Overall wait percentiles are nearly identical.** Most of the week the queue is short, and most waiting comes from one vision burst: 158 one-GPU jobs in about 5 minutes, bounded by the 10-node limit. When one team causes the contention, reordering the queue cannot create capacity.
- **Fairness is where the policies differ.** Under contention, round-robin stops the bursting team from blocking everyone else:
  - platform P95 falls from 50.0 to 26.6 minutes;
  - speech from 22.4 to 15.1;
  - nlp from 16.0 to 10.8.
  - The price is a small cost to vision (P95 +1.1 minutes) and a larger one to forecast (P95 13.7 against 7.0 minutes). Under FIFO, forecast's jobs often arrived just ahead of other teams' jobs and went first; under round-robin they wait their turn.
- **Cost is equal within 0.3%.** Round-robin packed slightly better: fewer launches, lower idle cost, higher utilization. That is an effect of placement order, not a designed property.
- GPU-hours differ slightly because the two runs saw different reclamations: the provider's random draws are keyed by launch sequence, and the policies launch different sequences.

### Node-slot scarcity sensitivity
Team round-robin, same trace and seed.

| Size up to gpu-l once alive nodes reach | Cost | Idle cost | Util. | Avg wait | P90 | P95 | Max |
|---|---|---|---|---|---|---|---|
| 50% of the limit | $3,007.42 | $905.63 | 69.5% | 15.30 | 57.67 | 64.12 | 73.06 |
| **70% (default)** | **$2,812.51** | $715.92 | 74.3% | 18.59 | 67.68 | 76.70 | 92.03 |
| never (pure cheapest-fit) | $2,721.09 | $651.08 | 75.3% | 28.93 | 102.30 | 115.62 | 131.89 |

The default is a middle setting: it cuts P95 wait by 34% for 3.4% more cost. If waiting is more expensive than GPUs, set `BROKER_NODE_SLOT_SCARCITY_FRACTION=0.5`. `scripts/run_replay.py` regenerates this table.

---

## What the people around the service asked for

These are opinions, not requirements, and they pull against each other. The numbers are from the team round-robin replay (`reports/replay_results.json`).

**ML engineers: "My job should start within 10 minutes. I don't care about your cost."** High weight on the goal, low weight on "don't care about cost".
- 66.4% of jobs started within 10 minutes. By team: forecast 93.8%, nlp 93.8%, speech 89.3%, platform 87.5%, vision 43.9%.
- A new node takes 4 to 8 minutes to boot, so a job that needs a new node can only just make 10 minutes. Keeping warm spare nodes would make it, but that is exactly the idle cost Finance complains about.
- The misses are almost all vision's own burst of 158 one-GPU jobs in about 5 minutes, against a hard limit of 10 nodes. No queue order can create capacity the provider caps. Round-robin makes sure that burst delays vision, not everyone else.
- The node-slot scarcity setting is the dial between the two: at 50% it cuts P95 wait from 76.7 to 64.1 minutes for 7% more cost ([table](#node-slot-scarcity-sensitivity)).

**Finance: "The bill doubled and about a third was idle time. Who is accountable?"** High weight: it is requirement 6.
- Idle time is visible, not hidden: in the replay it is $715.92 of $2,812.51 (25.5%), reported as its own "unallocated" line on `GET /costs`.
- Teams pay for the GPUs they hold while their jobs run. Idle time is not spread over teams, because no team caused it: it comes from the platform's choices (the idle timeout, the 10-minute minimum, boot time, node sizes). So the platform owner is accountable for the unallocated line, and the levers are platform settings.
- The idle reaper bounds it: an empty node lives at most 10 minutes past its last job.

**Security: "One team's data must never sit on a machine at the same time as another team's job."** Medium weight: a real concern, but stated as an opinion, and the exercise says jobs may share a node.
- Not enforced. In the replay, 143 of 479 jobs (29.9%) ran at the same time as another team's job on the same node.
- Enforcing it means a team can only use a node's free GPUs if no other team is on it. With 5 teams and a 10-node limit this would leave more GPUs idle and lengthen waits, which works against both points above. I have not measured that cost.
- If Security makes it a requirement, the change is in one place: Best Fit placement in `scheduler.py` skips nodes holding another team's open allocation, and launches size for one team only. The replay would then show the cost.

**Platform team (small): "We cannot be paged for this every week."** High weight: an unattended service is a design goal.
- Provider failures recover on their own: a failed launch keeps the job queued and launches a replacement, and capacity bursts use bounded exponential backoff, so there are no retry storms.
- Restarts lose nothing and relaunch nothing ([restart recovery](#restart-recovery)).
- Nothing is built for alerting. A sensible next step is alerts on two signals only: oldest queued job above a threshold, and unallocated cost share above a threshold.

---

## API reference

Interactive docs are at `/docs` (Swagger) and `/redoc`. Times are simulated, naive UTC.

The exercise asks for submit, get, cancel, list queue and nodes, and a cost report. Those six endpoints are below, plus the retrieval endpoint from the role track and one to move simulated time. Trace replay and retrieval evaluation are batch jobs, so they are scripts, not endpoints.

| Method | Path | Purpose |
|---|---|---|
| POST | `/jobs` | Submit a job. `idempotency_key` is required: the client makes one key per job and resends it on retry. 201 if new, 200 with the original job if the key repeats, 422 if invalid or the key is missing |
| GET | `/jobs/{id}` | Get one job (404 if unknown) |
| POST | `/jobs/{id}/cancel` | Cancel a queued or running job. Idempotent for cancelled jobs; 409 for SUCCEEDED or FAILED |
| GET | `/queue` | Queued jobs **in the order the scheduler will consider them** |
| GET | `/nodes` | Nodes, including allocated and free GPUs |
| GET | `/costs?start=&end=` | Cost and GPU-hours report for a window |
| POST | `/simulation/advance` | `{"minutes": 30}` or `{"seconds": 90}`: process events up to then. Returns the clock, queue and running counts, alive nodes, pending events and launch backoff |
| POST | `/retrieval/search` | `{"query": "...", "top_k": 5}` or `{"log": "...", "top_k": 5}` (exactly one; top_k 1–20) |

```bash
curl -s -X POST localhost:8000/jobs -H 'Content-Type: application/json' \
  -d '{"team":"team-alpha","gpus":4,"estimated_minutes":60,"priority":"high","idempotency_key":"experiment-001"}'
curl -s -X POST localhost:8000/simulation/advance -H 'Content-Type: application/json' -d '{"minutes":10}'
curl -s localhost:8000/jobs/1
curl -s 'localhost:8000/costs?start=2025-03-03T00:00:00&end=2025-03-03T06:00:00'
curl -s -X POST localhost:8000/retrieval/search -H 'Content-Type: application/json' \
  -d '{"log":"RuntimeError: CUDA out of memory","top_k":5}'
```

---

## Testing

`.venv/bin/pytest -q` → **138 tests, all passing, in about 1.5 seconds**: 69 behaviour tests plus one unused-import check per source file. The tests are offline and need no embedding model.

| File | Covers |
|---|---|
| `test_jobs_api.py` | Valid submission; invalid GPU count, priority, duration and team; missing team or idempotency key; duplicate idempotency key; 404/409/422; the queue, nodes, costs and simulation endpoints |
| `test_scheduler.py` | Launch and wait while provisioning; cheapest node type; placement on existing nodes and sharing; Best Fit; one provisioning node for several waiting jobs; no over-allocation under load; node limit; CapacityUnavailable backoff and recovery; failed launch keeps the job queued and retries; interruptible placement and reclamation |
| `test_lifecycle.py` | Completion; simulated failed and cancelled outcomes; cancelling queued and running jobs (GPUs released, idle timer started); repeated cancel; invalid transitions |
| `test_idle_reaper.py` | Idle termination; active-node and provisioning-node protection; minimum billing delays termination; no double termination |
| `test_costs.py` | GPU-hours; the $4.25 / $2.125 / $2.125 split; fully idle node; 10-minute minimum; window clipping; reconciliation against an independent recomputation; cost events |
| `test_restart.py` | Clock, nodes, allocations, events and idempotency survive a restart; no duplicate launches, including a restart while a node is provisioning |
| `test_fairness.py` | Priority order; team round-robin; FIFO within a team; aging; global FIFO |
| `test_retrieval.py` | JSONL validation; missing-resolution handling; preprocessing keeps technical tokens; redaction; top-k ranking; Precision@3 and @5; empty relevant set; search API validation; low-confidence flag |
| `test_generation.py` | Recommendation with citations; never outside the sources; unresolved matches reported, not invented; off-topic abstention; ambiguity flag; answer evaluation |
| `test_replay.py` | Time zone normalization, sorting, rejection and duplicate detection; failed and cancelled rows; wait and GPU-hour maths; identical output for the same seed; nearest-rank percentile |

---

## Assumptions and trade-offs

| Decision | Why |
|---|---|
| Time moves only on `/simulation/advance` (no background loop) | Deterministic and reproducible; makes the tests and the "replay in seconds" requirement trivial |
| Failed launches are billed from the request to the failure report, with the 10-minute minimum | The spec says billing starts at the launch request. Conservative, and visible as cost against `LAUNCH_FAILED` |
| Trace duplicates are collapsed through the idempotency key | Every field is identical, including random-looking runtimes, so these are client retries. Collapsing them exercises the real idempotency path, and they are reported |
| `failed` and `cancelled` rows end at start + actual_minutes | `actual_minutes` measures how long the job actually ran; all such rows still pay queue wait and cost |
| Integer job IDs | Unique and deterministic, which makes replay output reproducible. UUIDs would break tie ordering between runs |
| Round-robin is stateless and recomputed per pass | No pointer to persist or corrupt; fair within each pass. Fairness memory across passes would need usage-based weighting (future work) |
| Scheduling does not block on the head of the queue (backfill) | Better utilization. The risk is that large jobs wait behind a stream of small ones; aging and the scarcity rule reduce this, but nothing reserves capacity for them (see limitations) |
| Raw-cosine hybrid, not per-query min-max | Keeps scores comparable across queries, which is what makes the low-confidence flag possible |
| One process with a write lock around mutating requests | SQLite plus a single simulated clock; correctness over throughput for this exercise |

---

## Known limitations and future work

- **Scale:** SQLite, a single process, and one write lock. Production would need Postgres with row locks (`SELECT … FOR UPDATE SKIP LOCKED`) or a single scheduler leader.
- **Large-job starvation risk:** backfilling can delay 8-GPU jobs behind many small ones. Next step: reserve capacity for the head of the queue once it has waited longer than a threshold.
- **Interrupted jobs are not requeued** automatically; the next step is retry with a limit, placed on standard capacity.
- **No consolidation or bin-packing migration.** Fragmented nodes remain until their jobs finish.
- **Fairness has no usage memory.** A team that just used 500 GPU-hours gets the same turn as one that used none. Next step: weighted fair share based on recent GPU-hours.
- **Cost reports** load all nodes and allocations into memory. That is fine for a week of data, but would need SQL aggregation or rollups at scale. For live nodes inside their first 10 minutes, a window ending in the future includes the committed minimum-billing tail.
- **Retrieval:**
  - Only 59 documents and 18 labelled queries, so the tuned weights may not transfer. Treat the untuned hybrid (P@5 0.84) as the floor.
  - The concept map is hand-maintained.
  - Embeddings need a one-time model download.
  - Q13 and Q07 remain weak.
  - Generation is template-based. It is grounded and cannot hallucinate, but it only restates recorded fixes; it cannot adapt them to the specific log.
  - Next steps: a cross-encoder reranker, indexing past resolutions as a second field, and an optional local LLM that rewords the grounded answer while being required to cite the same IDs.
- **Replay** runs synchronously inside the request, about 8 seconds for both policies. A background task with polling would be better for larger traces.

---

## Time and scope

- **Started:** 2026-12-05, about 23:00 (when the project folder was created). **Finished:** TODO: fill in.
- **Hours worked, including time with AI tools:** TODO: fill in. This is well over the 3-hour cap.
- **Git history:** development started without version control, so the first commit imports the project as it stood then. Every commit after it is a real, separate step.

**Built for the 3-hour scope:** requirements 1–4 and 7, the cost report (6), retrieval with P@3 and P@5, and the trace replay with an analysis.

**Built past the cap:** the policy comparison (8) with its sensitivity table, interruptible nodes, semantic embeddings in the hybrid retriever, and the offline grounded answer evaluation.

**Cut or not built:**
- Team isolation on nodes (see [Security](#what-the-people-around-the-service-asked-for)).
- Preemption by high-priority jobs.
- Automatic requeue of jobs lost to interruptible reclamation.
- Usage-based fair share.
- Alerting.
- Endpoints beyond what the exercise asks for. An earlier version also had list jobs, get node, status, health, replay, evaluate and a grounded answer endpoint. They were removed to keep the API to the exercise's list; replay and evaluation run as scripts.

---

## AI tools used

I used Claude Code (Anthropic) as a pair programmer.
- **AI-generated:** the code skeleton, tests and README drafts.
- **Decided or verified by me against the real data:**
  - inspecting the data files and choosing how to handle each anomaly;
  - the scheduling and cost design;
  - removing the leaked query phrases from the concept map;
  - adding leave-one-out cross-validation;
  - adding the node-slot scarcity rule after reading the replay output;
  - every number in this README, which was produced by running the scripts.
