"""
Integration tests against the live FastAPI app. OVERRIDES_PATH/HISTORY_PATH
are monkeypatched to a tmp_path for every test so nothing here ever touches
the real data/overrides.json or data/optimization_history.csv.
"""
import pytest
from fastapi.testclient import TestClient

import api as api_module


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "OVERRIDES_PATH", str(tmp_path / "overrides.json"))
    monkeypatch.setattr(api_module, "HISTORY_PATH", str(tmp_path / "history.csv"))
    monkeypatch.setattr(api_module, "train_overrides", [])
    return TestClient(api_module.app)


def auth_headers(client, username="admin", password="Admin123"):
    resp = client.post("/login", json={"username": username, "password": password})
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_protected_endpoint_requires_auth(client):
    resp = client.get("/trains")
    assert resp.status_code == 401


def test_login_wrong_password_is_rejected(client):
    resp = client.post("/login", json={"username": "admin", "password": "wrong"})
    assert resp.status_code == 401


def test_login_success_returns_token_and_dashboard(client):
    resp = client.post("/login", json={"username": "occ", "password": "Occ123"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["role"] == "occsupervisor"
    assert body["dashboard"] == "occ_dashboard.html"
    assert body["token"]


def test_token_unlocks_protected_endpoint(client):
    headers = auth_headers(client)
    resp = client.get("/trains", headers=headers)
    assert resp.status_code == 200


def test_logout_invalidates_the_token(client):
    headers = auth_headers(client)
    logout_resp = client.post("/logout", headers=headers)
    assert logout_resp.status_code == 200

    after = client.get("/trains", headers=headers)
    assert after.status_code == 401


def test_override_apply_and_remove_round_trip(client, tmp_path):
    headers = auth_headers(client)

    resp = client.post(
        "/override",
        json={"train_id": "T01", "action": "standby", "force": False},
        headers=headers,
    )
    assert resp.status_code == 200
    assert (tmp_path / "overrides.json").exists()

    listed = client.get("/overrides", headers=headers).json()["overrides"]
    assert any(o["train_id"] == "T01" for o in listed)

    delete_resp = client.delete("/override/T01", headers=headers)
    assert delete_resp.status_code == 200

    listed_after = client.get("/overrides", headers=headers).json()["overrides"]
    assert not any(o["train_id"] == "T01" for o in listed_after)


def test_optimize_endpoint_returns_a_solution(client):
    headers = auth_headers(client)
    resp = client.post("/optimize", json={"required_trains": 5}, headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert "service" in body["solution"]
