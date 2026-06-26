import time

import pytest

import config
import executor
import server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PAPER", "true")
    config.reload()
    executor.reset_client()
    # Fresh manager per test so state never leaks between tests
    server.manager = server.BotManager()
    app = server.app
    app.config.update(TESTING=True)
    yield app.test_client()
    server.manager.stop()
    # Let the bot thread unwind
    for _ in range(50):
        if not server.manager.is_running():
            break
        time.sleep(0.05)
    config.reload()
    executor.reset_client()


def _wait_running(mgr, want, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if mgr.is_running() == want:
            return True
        time.sleep(0.05)
    return mgr.is_running() == want


class TestRoutes:
    def test_index_served(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert b"NEXUS" in r.data

    def test_state_idle_before_start(self, client):
        r = client.get("/api/state")
        assert r.status_code == 200
        data = r.get_json()
        assert data["running"] is False
        assert data["positions"] == []
        assert data["scan"] == []
        assert "pairs" in data and "max_concurrent" in data

    def test_start_simulate_then_state_then_stop(self, client):
        r = client.post("/api/start", json={"simulate": True, "PAIRS": "BTC-USD,ETH-USD"})
        assert r.status_code == 200
        assert r.get_json()["ok"] is True
        assert _wait_running(server.manager, True)

        # The simulated feed seeds history immediately, so scores appear fast
        data = None
        for _ in range(40):
            data = client.get("/api/state").get_json()
            scored = [s for s in data["scan"] if s["score"] is not None]
            if data["running"] and scored:
                break
            time.sleep(0.05)
        assert data["running"] is True
        assert data["mode"] == "SIMULATE"
        assert len(data["scan"]) == 2
        assert any(s["price"] is not None for s in data["scan"])

        r = client.post("/api/stop")
        assert r.status_code == 200
        assert r.get_json()["ok"] is True
        assert _wait_running(server.manager, False)

    def test_double_start_is_rejected(self, client):
        client.post("/api/start", json={"simulate": True})
        assert _wait_running(server.manager, True)
        r = client.post("/api/start", json={"simulate": True})
        assert r.status_code == 409
        assert r.get_json()["ok"] is False

    def test_stop_when_idle_is_rejected(self, client):
        r = client.post("/api/stop")
        assert r.status_code == 409
        assert r.get_json()["ok"] is False

    def test_overrides_applied(self, client):
        client.post("/api/start", json={
            "simulate": True, "CAPITAL": "250", "MIN_SCORE": "4",
            "PAIRS": "ETH-USD,SOL-USD", "MAX_CONCURRENT": "2",
        })
        assert _wait_running(server.manager, True)
        data = client.get("/api/state").get_json()
        assert data["capital"] == 250.0
        assert data["min_score"] == 4
        assert data["pairs"] == ["ETH-USD", "SOL-USD"]
        assert data["max_concurrent"] == 2

    def test_blank_pairs_scans_default_universe(self, client):
        client.post("/api/start", json={"simulate": True})
        assert _wait_running(server.manager, True)
        data = client.get("/api/state").get_json()
        assert data["pairs"] == config.DEFAULT_PAIRS

    def test_live_start_without_keys_reports_error(self, client, monkeypatch):
        # No keys + live (PAPER=false) should fail validation cleanly
        monkeypatch.setenv("COINBASE_API_KEY_NAME", "")
        monkeypatch.setenv("COINBASE_PRIVATE_KEY", "")
        r = client.post("/api/start", json={"simulate": False, "PAPER": "false"})
        assert r.status_code == 409
        assert r.get_json()["ok"] is False
        assert not server.manager.is_running()
