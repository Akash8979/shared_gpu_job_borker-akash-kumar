# Code walkthrough

This guide follows real requests through the code, one step at a time. It is meant for reading before the interview. Every step links to the exact function.

## 1. The one idea to hold on to

The code has three parts. Only the middle one has real logic.

```
  HTTP glue                  The brain                         Memory
  ─────────                  ─────────                         ──────
  routes/  views/            app/broker/broker.py   ──────►    SQLite
  services/  models/           (the Broker class)              (app/broker/tables.py)
        │                          ▲
        └──── calls ───────────────┘
```

- **HTTP glue** (`routes/`, `views/`, `services/`, `models/`): turns an HTTP request into a call on the `Broker`, and the answer back into JSON. **There is no scheduling logic here.** If you are lost, skip these folders.
- **The brain** (`app/broker/`): every decision about jobs, nodes, time and money.
- **Memory** (SQLite): the only place state lives. Nothing important is kept in Python variables between requests.

### How one HTTP request passes through the glue

All 8 endpoints follow the same 4 hops. Learn it once:

| Hop | Folder | What it does | Example for `POST /jobs` |
|---|---|---|---|
| 1 | `routes/` | Says "this URL calls this function" | [routes/jobs.py:9](../app/routes/jobs.py#L9) |
| 2 | `views/` | Gets a `Broker` for this request, turns errors into HTTP codes (404, 409) | [views/jobs.py:14](../app/views/jobs.py#L14) |
| 3 | `services/` | Converts the request model into a broker call, and the result into a response model | [services/jobs.py:11](../app/services/jobs.py#L11) |
| 4 | `app/broker/` | **The real work** | [broker.py:73](../app/broker/broker.py#L73) `Broker.submit_job` |

`models/` holds the Pydantic shapes (what JSON goes in and out). That is where validation happens: for example, `gpus` must be 1, 2, 4 or 8 ([models/jobs.py](../app/models/jobs.py)). A bad value never reaches the broker; FastAPI answers 422.

Where does the `Broker` come from? [views/dependencies.py:19](../app/views/dependencies.py#L19), `broker_for_request`:
1. take the app's write lock, so two requests never change state at the same time;
2. open a database session and build a `Broker` on it;
3. run the handler;
4. commit. If the handler raised an error, nothing is committed.

## 2. What is inside the brain

`Broker` ([broker.py:52](../app/broker/broker.py#L52)) builds one helper for each job to do. Each helper has its own file:

| Helper | File | Its single job |
|---|---|---|
| `SimulatedClock` | [clock.py](../app/broker/clock.py) | Holds "now". Stored in the `sim_state` table, so it survives a restart |
| `FakeCloudProvider` | [provider.py](../app/broker/provider.py) | Pretends to be the cloud: launch, terminate, boot delays, failures, bursts |
| `JobLifecycle` | [lifecycle.py](../app/broker/lifecycle.py) | **The only place a job's status changes** (QUEUED → RUNNING → ...) |
| `QueuePolicy` | [fairness.py](../app/broker/fairness.py) | Decides the **order** of the queue. Nothing else |
| `Scheduler` | [scheduler.py](../app/broker/scheduler.py) | The pass: goes through the queue, asks `NodeManager` for a node, launches when needed, backs off on provider errors |
| `NodeManager` | [nodes.py](../app/broker/nodes.py) | **All node logic in one file**: free GPUs, Best Fit, which node type to launch, launch, provider events (ready, failed, reclaimed), terminate, idle reaping |
| `CostAccountingService` | [costs.py](../app/broker/costs.py) | Works out the bill and who pays |
| `EventEngine` | [events.py](../app/broker/events.py) | Moves time forward, one event at a time |
| `Repository` | [repository.py](../app/broker/repository.py) | Small database queries used by all of the above |

Two methods on `Broker` matter most:
- **`schedule_and_reap()`** ([broker.py:120](../app/broker/broker.py#L120)): run one scheduling pass, then idle reaping. It runs **after every change**: a submit, a cancel, and every event.
- **`advance()`** ([broker.py:114](../app/broker/broker.py#L114)): move time forward through the event engine.

## 3. Story: one job, from submit to bill

We follow one job with real numbers. A 4-GPU job, estimated at 60 minutes, is submitted at 00:00. To keep it simple, the node boots in 5 minutes. In the real settings boot time is random, 4 to 8 minutes.

### Step 1: submit at 00:00 (`POST /jobs`)

[Broker.submit_job](../app/broker/broker.py#L73):
1. **Idempotency check.** If the key was seen before, return the old job and stop (the API then answers 200, not 201).
2. Create a `Job` row with status `QUEUED` and `submitted_at = 00:00`.
3. Insert it with a **unique constraint** on the key. If two identical requests race, the second insert fails with `IntegrityError`, and we return the first job. The database is the real guard, not the `if` in point 1.
4. Call `schedule_and_reap()`.

The scheduling pass, [Scheduler.run_scheduling_pass](../app/broker/scheduler.py#L59):
1. Ask the fairness policy for the queue order. There is one job.
2. Look for a READY node with enough free GPUs ([select_best_fit_node](../app/broker/nodes.py#L60)). There are no nodes.
3. Look for a PROVISIONING node that will have room. There are none.
4. So the job is **unplaced**. [launch_nodes_for_unplaced_jobs](../app/broker/scheduler.py#L83) picks a node type with [select_node_type](../app/broker/nodes.py#L71): the cheapest that fits 4 GPUs is **gpu-m** (4 GPUs, $4.50/h).
5. [NodeManager.launch_node](../app/broker/nodes.py#L82) calls [provider.launch_node](../app/broker/provider.py#L71), which returns at once with a **PROVISIONING** node and sets `next_transition_at = 00:05`. Billing starts **now**, at 00:00.

The job is still QUEUED. That is correct: the node is not ready yet.

### Step 2: advance 10 minutes (`POST /simulation/advance {"minutes": 10}`)

[EventEngine.advance_to](../app/broker/events.py#L89) is a loop:

```
while the next due event is at or before the target time (00:10):
    move the clock to that event's time
    handle the event
    schedule_and_reap()
    commit
move the clock to 00:10
```

[find_next_due_event](../app/broker/events.py#L66) looks in two places:
- the provider's nodes (`next_transition_at`), for boot, failure and reclaim events;
- the broker's `sim_events` table, for `JOB_FINISH`, `JOB_SUBMIT`, `RETRY_LAUNCH` and `IDLE_CHECK`.

It takes the earliest. If two events happen at the same time, provider events go first, then `JOB_FINISH`, then the rest. The reason: free capacity becomes known before new work is placed.

The loop runs like this:
1. The next event is the provider's node boot at **00:05**. The clock jumps to 00:05.
2. [provider.process_events](../app/broker/provider.py#L152) flips the node to READY and returns a `NODE_READY` event.
3. [Broker.handle_provider_event](../app/broker/broker.py#L128) passes it to [NodeManager.apply_provider_event](../app/broker/nodes.py#L100), which marks our `Node` row READY.
4. `schedule_and_reap()` runs. Now there is a READY node with 4 free GPUs, so [lifecycle.start_job](../app/broker/lifecycle.py#L43):
   - moves the job QUEUED → RUNNING, with `started_at = 00:05`;
   - creates an `Allocation` row (job, node, team, 4 GPUs, start 00:05). **Allocations are how we know which GPUs are taken**;
   - adds a `JOB_FINISH` event at 00:05 + 60 min = **01:05**.
5. There are no more events before 00:10, so the clock is set to 00:10.

The job waited **5 minutes** (00:00 → 00:05).

### Step 3: advance past the finish (`POST /simulation/advance {"minutes": 70}`)

1. The `JOB_FINISH` event at **01:05** fires. [Broker.handle_broker_event](../app/broker/broker.py#L141) calls [lifecycle.finish_job](../app/broker/lifecycle.py#L59):
   - the job becomes SUCCEEDED;
   - its allocation gets `ended_at = 01:05`;
   - the node has no open allocations left, so `idle_since = 01:05` starts the idle timer.
2. `schedule_and_reap()` runs idle reaping, [NodeManager.reap_idle_nodes](../app/broker/nodes.py#L135):
   - termination time = the later of `idle_since + 10 min` (01:15) and `launched_at + 10 min minimum billing` (00:10). That is **01:15**;
   - it is not 01:15 yet, so the reaper adds an `IDLE_CHECK` event at 01:15.
3. The `IDLE_CHECK` event at **01:15** fires. It does nothing by itself; its only purpose is to wake the system up. Then `schedule_and_reap()` runs, and the reaper sees the time has come. [NodeManager.terminate_node](../app/broker/nodes.py#L119) terminates the node and writes a `CostEvent` audit row.

### Step 4: the bill (`GET /costs`)

[CostAccountingService.build_cost_report](../app/broker/costs.py#L74) works from **time intervals**, not from finished jobs.

| | Interval | Maths | Cost |
|---|---|---|---|
| Node bill | 00:00 → 01:15 (75 min) | 4.50 × 75/60 | **$5.625** |
| Team pays | allocation 00:05 → 01:05 (60 min), 4 of 4 GPUs | 4.50 × 4/4 × 60/60 | **$4.50** |
| Unallocated | everything else: 5 min booting + 10 min idle | 5.625 − 4.50 | **$1.125** |

The rule is: **team cost + unallocated = node bill, always.** If two teams share a node, each pays its share of the GPUs: 2 of 8 GPUs means 2/8 of the price while the job runs ([compute_node_cost](../app/broker/costs.py#L56)).

## 4. Other stories, in short

### Cancel (`POST /jobs/{id}/cancel`)
[lifecycle.cancel_job](../app/broker/lifecycle.py#L68):
- already CANCELLED: return it unchanged, so a retried cancel is safe;
- QUEUED: becomes CANCELLED, and the scheduler will never see it again;
- RUNNING: becomes CANCELLED and its allocation is closed, so the GPUs are free. If the node is now empty, its idle timer starts;
- SUCCEEDED or FAILED: [transition_job](../app/broker/lifecycle.py#L38) raises `InvalidTransition`, and the view turns that into **409**.

The finished job's `JOB_FINISH` event still fires later. [handle_broker_event](../app/broker/broker.py#L141) ignores it, because the job is no longer RUNNING.

### The provider says "no capacity"
In [launch_nodes_for_unplaced_jobs](../app/broker/scheduler.py#L83), `CapacityUnavailable` is caught on purpose:
- [schedule_launch_retry](../app/broker/scheduler.py#L120) sets a backoff of 1, 2, 4 ... up to 32 minutes, stored in `sim_state`, plus one `RETRY_LAUNCH` wake-up event;
- during the backoff **no launches are tried**, but jobs are still placed on nodes that already exist;
- a successful launch, or the provider's `CAPACITY_RECOVERED` event, resets the backoff.

So the system keeps working and never loops on retries.

### A launch never becomes ready (about 3%)
The provider decides this at launch time and reports it 15 minutes later as `LAUNCH_FAILED`. [apply_provider_event](../app/broker/nodes.py#L100) marks the node FAILED. **The job is not failed**: it is still QUEUED, so the next scheduling pass launches a replacement.

### Fairness (the queue order)
[TeamRoundRobinPolicy.order_queue](../app/broker/fairness.py#L47):
1. group jobs by priority: high, then normal, then low. A job moves up one level for every 120 minutes it waits (aging), so low priority cannot wait forever;
2. inside a group, teams take turns, one job each;
3. inside a team, first come, first served.

The order is rebuilt from the database every pass, so there is nothing extra to save.

### Restart
Nothing special happens at startup. [create_app](../app/main.py#L26) opens the same SQLite file:
- the clock reads its time from `sim_state` ([clock.py:19](../app/broker/clock.py#L19));
- provider nodes still have their `next_transition_at`, so a booting node finishes booting on time;
- pending `sim_events` (job finishes, idle checks) are still in the table.

The next `advance` simply carries on. Nothing is relaunched, so there are no duplicate nodes.

### Trace replay (`scripts/run_replay.py`)
[run_replay](../app/broker/replay.py#L225):
1. [load_trace](../app/broker/replay.py#L110) reads the CSV, converts time zones to UTC, rejects invalid rows (gpus 3 and 16) with a reason, and gives duplicate rows the same idempotency key;
2. it creates a fresh **in-memory** database and a `Broker` on it;
3. every row becomes a `JOB_SUBMIT` event at its `submitted_at`;
4. `run_until_idle()` runs the same event loop as the API until nothing is left;
5. [collect_replay_metrics](../app/broker/replay.py#L182) reads the waits and costs from the database.

**There is no separate simulator.** The replay drives exactly the same `Broker` the API uses. The only difference: a trace row carries `actual_minutes` and an outcome, so `JOB_FINISH` fires at the real runtime with that outcome.

### Retrieval (`POST /retrieval/search`)
The retriever is built once, on the first request ([dependencies.py:26](../app/views/dependencies.py#L26)), from `data/01b_failure_logs.jsonl`. For each search ([retriever.py](../app/retrieval/retriever.py), `FailureRetriever.search`):
1. **Clean the text** ([preprocessing.py](../app/retrieval/preprocessing.py)): drop INFO/DEBUG/WARN lines and lines that appear in many logs, lowercase it, and keep technical tokens like `137` and `libcudnn.so.8`.
2. **Add concept tokens**: "OOMKilled", "out of memory" and "137" all add `concept_gpu_oom`, so different words for the same problem match.
3. **Score every past failure** with character n-gram TF-IDF (weight 0.75) and, if installed, sentence embeddings (weight 0.25).
4. **Return the top k** with id, score, log, resolution, and `resolution_recorded: false` plus a note when no fix was recorded. If even the best score is below 0.2, `low_confidence` is true, meaning "nothing similar exists".

## 5. "How would you change ...?": where to look

These are likely live-coding questions.

| Change | Where |
|---|---|
| Different idle timeout, node limit, prices | [settings.py](../app/settings.py) (each one is also an environment variable) |
| Change when idle nodes are terminated | `termination_due_at` in [nodes.py](../app/broker/nodes.py#L129) |
| Never put two teams on one node (Security) | `select_best_fit_node` in [nodes.py](../app/broker/nodes.py#L60): skip nodes with another team's open allocation |
| High priority may stop running jobs (preemption) | [scheduler.py](../app/broker/scheduler.py), and a new RUNNING → QUEUED transition in [lifecycle.py](../app/broker/lifecycle.py#L21) |
| New fairness policy | Add a class with `order_queue` in [fairness.py](../app/broker/fairness.py) and register it in `build_queue_policy` |
| Requeue jobs from a reclaimed interruptible node | The `NODE_RECLAIMED` branch of `handle_provider_event` in [broker.py](../app/broker/broker.py#L128) |
| Spread idle cost over teams | `compute_node_cost` in [costs.py](../app/broker/costs.py#L56) |
| Add an endpoint | A model in `models/`, a function in `services/`, a handler in `views/`, one `add_api_route` line in `routes/` |
| Make retrieval better | The concept map in [preprocessing.py](../app/retrieval/preprocessing.py), the weights in [settings.py](../app/settings.py); re-check with `scripts/run_retrieval_eval.py` |

## 6. Suggested reading order (about one hour)

1. [broker.py](../app/broker/broker.py): the whole flow in 200 lines. Read `submit_job`, `schedule_and_reap`, and both `handle_*_event` methods.
2. [events.py](../app/broker/events.py): the time loop. `advance_to` is 10 lines.
3. [scheduler.py](../app/broker/scheduler.py): `run_scheduling_pass`.
4. [lifecycle.py](../app/broker/lifecycle.py): the state machine table at the top.
5. [nodes.py](../app/broker/nodes.py) (every node decision, top to bottom) and [costs.py](../app/broker/costs.py).
6. [provider.py](../app/broker/provider.py): only `launch_node` and `_apply_due_transition`.
7. [tests/test_scheduler.py](../tests/test_scheduler.py) and [tests/test_costs.py](../tests/test_costs.py): short, concrete examples of each rule.
8. Last, one glue path: [routes/jobs.py](../app/routes/jobs.py) → [views/jobs.py](../app/views/jobs.py) → [services/jobs.py](../app/services/jobs.py).

You can skip `replay.py` loading details, `evaluator.py` and `generator.py` until the rest is clear.
