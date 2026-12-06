from datetime import datetime

from app.broker.replay import load_trace, nearest_rank_percentile, run_replay
from app.broker.tables import JobStatus

HEADER = "submitted_at,team,gpus,estimated_minutes,actual_minutes,priority,outcome\n"


def write_trace(tmp_path, rows: list[str]):
    path = tmp_path / "trace.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def test_loader_normalizes_sorts_rejects_and_flags_duplicates(tmp_path):
    path = write_trace(tmp_path, [
        "2025-03-03T02:00:00Z,vision,1,30,20,normal,succeeded",
        "2025-03-03T02:30:00+01:00,nlp,2,30,20,high,succeeded",  # 01:30Z: earlier than the line above
        "2025-03-03T03:00:00Z,nlp,3,30,20,normal,succeeded",      # invalid GPU count
        "2025-03-03T03:00:00Z,nlp,16,30,20,normal,succeeded",     # invalid GPU count
        "2025-03-03T02:00:00Z,vision,1,30,20,normal,succeeded",   # exact duplicate of line 2
        "not-a-date,vision,1,30,20,normal,succeeded",
    ])
    trace = load_trace(path)
    assert trace.total_rows == 6
    assert [r.line for r in trace.rows] == [3, 2, 6]
    assert trace.rows[0].submitted_at == datetime(2025, 3, 3, 1, 30)
    assert {r["line"] for r in trace.rejected} == {4, 5, 7}
    assert trace.duplicates == [{"line": 6, "duplicate_of_line": 2}]
    assert trace.timezone_converted == 1 and trace.out_of_order == 1


def test_replay_processes_events_and_handles_failed_and_cancelled_rows(tmp_path):
    path = write_trace(tmp_path, [
        "2025-03-03T00:00:00Z,vision,1,30,20,normal,succeeded",
        "2025-03-03T00:00:00Z,nlp,1,60,3,normal,failed",
        "2025-03-03T00:10:00Z,nlp,4,60,15,low,cancelled",
        "2025-03-03T00:00:00Z,vision,1,30,20,normal,succeeded",
    ])
    result = run_replay(load_trace(path), "team_round_robin")
    assert result["jobs_submitted"] == 3  # duplicate collapsed by idempotency
    assert result["job_outcomes"] == {JobStatus.CANCELLED.value: 1, JobStatus.FAILED.value: 1, JobStatus.SUCCEEDED.value: 1}
    assert result["waits"]["jobs"] == 3  # failed and cancelled rows still wait and run
    assert result["waits"]["p50_wait_minutes"] == 5.0  # every job waits for a 5-minute boot
    # GPU-hours: 1*20min + 1*3min + 4*15min = 83 GPU-minutes
    assert abs(result["total_gpu_hours"] - 83 / 60) < 1e-3
    assert result["total_cost"] > 0 and result["simulated_end"] > result["simulated_start"]


def test_replay_is_reproducible_with_same_seed(tmp_path, configure):
    rows = [f"2025-03-03T{h:02d}:{m:02d}:00Z,team{(h + m) % 3},{[1, 2, 4, 8][m % 4]},60,{20 + m},normal,succeeded"
            for h in range(6) for m in (0, 15, 30, 45)]
    trace = load_trace(write_trace(tmp_path, rows))
    configure(LAUNCH_FAILURE_PROBABILITY=0.2, CAPACITY_BURST_PROBABILITY=0.1, STARTUP_MIN_MINUTES=4, STARTUP_MAX_MINUTES=8)
    first = run_replay(trace, "global_fifo")
    second = run_replay(trace, "global_fifo")
    for result in (first, second):
        result.pop("wall_clock_seconds")
    assert first == second


def test_nearest_rank_percentile():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert nearest_rank_percentile(values, 50) == 50
    assert nearest_rank_percentile(values, 90) == 90
    assert nearest_rank_percentile(values, 95) == 100
    assert nearest_rank_percentile([], 50) is None
