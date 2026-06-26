"""Web dashboard backend for the NEXUS SCALPER bot.

A thin Flask layer over the existing ``NexusBot``: it runs one bot in a
background thread and exposes its live state as JSON, plus start/stop
controls. The trading logic lives entirely in main.py / executor.py — this
file only orchestrates and serves the UI.

Run:
    python server.py
Then open http://127.0.0.1:5000
"""

import logging
import os
import threading

from flask import Flask, jsonify, request, send_from_directory

import config
import executor
from main import NexusBot

log = logging.getLogger("nexus.server")

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"),
            static_url_path="")

# Settings the dashboard is allowed to override before a run
_OVERRIDE_KEYS = (
    "PAPER", "SANDBOX", "CAPITAL", "PROFIT_TARGET", "SESSION_HOURS",
    "PAIR", "PAIRS", "MIN_SCORE", "MAX_CONCURRENT", "MAX_HOLD_MINUTES",
    "COOLDOWN_SECONDS", "MAX_SPREAD_PCT", "TRAIL_PCT",
    "ORDER_TYPE", "MAKER_FEE_PCT", "TAKER_FEE_PCT", "FEE_REBATE_PCT",
    "REGIME_VOLATILE_ATR", "REGIME_TRENDING_ATR", "REGIME_TRENDING_EMA",
)


class BotManager:
    """Owns the single running bot + its thread."""

    def __init__(self):
        self._bot = None
        self._thread = None
        self._error = None
        self._lock = threading.Lock()

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, simulate=False, overrides=None):
        with self._lock:
            if self.is_running():
                return False, "Bot is already running"

            overrides = dict(overrides or {})
            # A simulated run is always paper (no keys, offline feed)
            if simulate:
                overrides["PAPER"] = "true"
            # Blank pair list means "scan the whole default universe". Set it
            # explicitly so a previous run's selection never leaks via the env.
            if not str(overrides.get("PAIRS", "")).strip():
                overrides["PAIRS"] = ",".join(config.DEFAULT_PAIRS)
            for key in _OVERRIDE_KEYS:
                if key in overrides and overrides[key] not in (None, ""):
                    os.environ[key] = str(overrides[key])

            config.reload()
            executor.reset_client()
            try:
                config.validate()
            except ValueError as exc:
                return False, str(exc)

            self._error = None
            self._bot = NexusBot(simulate=simulate, headless=True)
            self._thread = threading.Thread(
                target=self._run, name="nexus-bot", daemon=True
            )
            self._thread.start()
            return True, "started"

    def _run(self):
        try:
            self._bot.run()
        except Exception as exc:  # surface crashes to the dashboard
            self._error = f"{type(exc).__name__}: {exc}"
            log.exception("Bot thread crashed")

    def stop(self):
        with self._lock:
            if self._bot is not None and self.is_running():
                self._bot.request_stop("Stopped from dashboard")
                return True, "stopping"
            return False, "Bot is not running"

    def state(self):
        bot = self._bot
        if bot is None:
            return self._idle_state()
        snap = bot.snapshot()
        snap["running"] = self.is_running()
        snap["error"] = self._error
        return snap

    def _idle_state(self):
        """State shown before the bot has ever been started."""
        return {
            "running": False,
            "error": self._error,
            "mode": "PAPER" if config.PAPER else (
                "SANDBOX" if config.SANDBOX else "LIVE"),
            "pairs": list(config.PAIRS),
            "max_concurrent": config.MAX_CONCURRENT,
            "max_hold_minutes": config.MAX_HOLD_MINUTES,
            "order_type": config.ORDER_TYPE,
            "fee_round_trip_pct": config.ROUND_TRIP_FEE_PCT,
            "fee_rebate_pct": config.FEE_REBATE_PCT,
            "trail_pct": config.TRAIL_PCT,
            "open_count": 0,
            "scan": [],
            "positions": [],
            "total_profit": 0.0,
            "wins": 0,
            "losses": 0,
            "trades": 0,
            "win_rate": 0.0,
            "balance": config.CAPITAL,
            "capital": config.CAPITAL,
            "profit_target": config.PROFIT_TARGET,
            "session_hours": config.SESSION_HOURS,
            "min_score": config.MIN_SCORE,
            "elapsed_seconds": 0,
            "remaining_seconds": config.SESSION_HOURS * 3600,
            "stopped": False,
            "stop_reason": None,
            "events": [],
        }


manager = BotManager()


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/state")
def api_state():
    return jsonify(manager.state())


@app.route("/api/start", methods=["POST"])
def api_start():
    body = request.get_json(silent=True) or {}
    simulate = bool(body.get("simulate", False))
    overrides = {k: body[k] for k in _OVERRIDE_KEYS if k in body}
    ok, message = manager.start(simulate=simulate, overrides=overrides)
    status = 200 if ok else 409
    return jsonify({"ok": ok, "message": message}), status


@app.route("/api/stop", methods=["POST"])
def api_stop():
    ok, message = manager.stop()
    status = 200 if ok else 409
    return jsonify({"ok": ok, "message": message}), status


def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    host = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("DASHBOARD_PORT", "5000"))
    print(f"NEXUS SCALPER dashboard -> http://{host}:{port}")
    # threaded=True so /api/state stays responsive while the bot thread runs;
    # use_reloader=False so we don't spawn a second bot.
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
