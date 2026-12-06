import pytest

VALID = {"team": "team-alpha", "gpus": 4, "estimated_minutes": 60, "priority": "high", "idempotency_key": "experiment-001"}


def test_valid_submission_returns_201_and_queued_job(client):
    response = client.post("/jobs", json=VALID)
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "QUEUED"
    assert body["requested_gpus"] == 4
    assert body["id"] > 0


@pytest.mark.parametrize("field,value", [
    ("gpus", 3), ("gpus", 16), ("gpus", 0),
    ("priority", "urgent"),
    ("estimated_minutes", 0), ("estimated_minutes", -5),
    ("team", ""),
])
def test_invalid_submission_is_rejected(client, field, value):
    response = client.post("/jobs", json={**VALID, field: value})
    assert response.status_code == 422


def test_team_is_mandatory(client):
    body = {k: v for k, v in VALID.items() if k != "team"}
    assert client.post("/jobs", json=body).status_code == 422


def test_duplicate_idempotency_key_returns_original_job(client):
    first = client.post("/jobs", json=VALID)
    second = client.post("/jobs", json={**VALID, "gpus": 8})
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["requested_gpus"] == 4
    assert len(client.get("/jobs").json()) == 1


def test_unknown_job_is_404(client):
    assert client.get("/jobs/999").status_code == 404
    assert client.post("/jobs/999/cancel").status_code == 404


def test_cancel_is_repeatable_and_terminal_jobs_cannot_be_cancelled(client):
    job_id = client.post("/jobs", json=VALID).json()["id"]
    assert client.post(f"/jobs/{job_id}/cancel").json()["status"] == "CANCELLED"
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 200

    other = client.post("/jobs", json={**VALID, "idempotency_key": "e2", "estimated_minutes": 10}).json()["id"]
    client.post("/simulation/advance", json={"minutes": 30})
    assert client.get(f"/jobs/{other}").json()["status"] == "SUCCEEDED"
    assert client.post(f"/jobs/{other}/cancel").status_code == 409


def test_queue_nodes_costs_and_simulation_endpoints(client):
    client.post("/jobs", json=VALID)
    assert client.get("/queue").json()["length"] == 1
    status = client.post("/simulation/advance", json={"minutes": 6}).json()["status"]
    assert status["running_jobs"] == 1
    nodes = client.get("/nodes").json()
    assert nodes[0]["state"] == "READY" and nodes[0]["free_gpus"] == 0
    assert client.get(f"/nodes/{nodes[0]['id']}").status_code == 200
    assert client.get("/nodes/999").status_code == 404
    costs = client.get("/costs").json()
    assert costs["total_cost"] > 0
    assert client.get("/costs", params={"start": "2025-03-03T01:00:00", "end": "2025-03-03T00:00:00"}).status_code == 422
    assert client.post("/simulation/advance", json={}).status_code == 422
    assert client.get("/health").json() == {"status": "ok"}
