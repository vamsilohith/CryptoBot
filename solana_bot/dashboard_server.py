"""Live dashboard server for the Solana bot.

Runs a Flask app in a background daemon thread on port 8080.
The bot calls update_state(), record_open(), record_close() to push data in;
the browser polls /api/state, /api/trades, /api/log every 5 seconds.
"""

import logging
import threading
import time
from collections import deque
from datetime import datetime

_state = {
    "mode":          "PAPER",
    "balance":       0.0,
    "start_balance": 0.0,
    "start_time":    time.time(),
    "positions":     {},
    "prices":        {},
    "trade_count":   0,
    "bot_status":    "running",   # running | paused | stopped
}
_trades: deque = deque(maxlen=100)   # newest first (CLOSE events only for count)
_log:    deque = deque(maxlen=200)   # newest first

_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Bot control state — main.py polls these via get_bot_control() / pop_position_actions()
# ---------------------------------------------------------------------------
_bot_control: dict = {"action": None}   # action: "pause" | "start" | "stop" | "restart"
_position_actions: dict = {}            # pos_key → "stay" | "close"


def get_bot_control() -> str | None:
    """Return and clear the pending bot control action (called by main.py)."""
    with _lock:
        action = _bot_control["action"]
        _bot_control["action"] = None
        return action


def pop_position_actions() -> dict:
    """Return and clear all pending position actions (called by main.py)."""
    with _lock:
        result = dict(_position_actions)
        _position_actions.clear()
    return result


def set_bot_status(status: str):
    """Called by main.py to update displayed bot status."""
    with _lock:
        _state["bot_status"] = status

log = logging.getLogger("solana.dashboard")


# ---------------------------------------------------------------------------
# Public API — called by main.py
# ---------------------------------------------------------------------------

def start(port: int = 8080, paper: bool = True):
    """Launch the Flask dashboard in a daemon thread."""
    try:
        from flask import Flask, jsonify, send_from_directory, request
        import os
    except ImportError:
        log.warning("Flask not installed — dashboard disabled (pip install flask)")
        return

    with _lock:
        _state["mode"] = "PAPER" if paper else "LIVE"

    app = Flask(__name__)
    _dir = os.path.dirname(__file__)

    @app.route("/")
    def index():
        return send_from_directory(_dir, "dashboard.html")

    @app.route("/api/state")
    def api_state():
        with _lock:
            snapshot = dict(_state)
            snapshot["elapsed_h"] = round((time.time() - snapshot["start_time"]) / 3600, 2)
            snapshot["pnl"] = round(snapshot["balance"] - snapshot["start_balance"], 4)
            # Only count CLOSE events — open events are shown in positions section
            snapshot["trade_count"] = sum(1 for t in _trades if t.get("action") == "CLOSE")
            snapshot["server_time"] = datetime.now().strftime("%H:%M:%S")
        return jsonify(snapshot)

    @app.route("/api/trades")
    def api_trades():
        with _lock:
            # Return only CLOSE events for trade history
            return jsonify([t for t in _trades if t.get("action") == "CLOSE"])

    @app.route("/api/log")
    def api_log():
        with _lock:
            return jsonify(list(_log))

    # ── Bot control endpoints ─────────────────────────────────────────────
    @app.route("/api/bot/start", methods=["POST"])
    def api_bot_start():
        with _lock:
            _bot_control["action"] = "start"
            _state["bot_status"] = "running"
        return jsonify({"ok": True, "status": "running"})

    @app.route("/api/bot/stop", methods=["POST"])
    def api_bot_stop():
        with _lock:
            _bot_control["action"] = "stop"
            _state["bot_status"] = "stopped"
        return jsonify({"ok": True, "status": "stopped"})

    @app.route("/api/bot/pause", methods=["POST"])
    def api_bot_pause():
        with _lock:
            _bot_control["action"] = "pause"
            _state["bot_status"] = "paused"
        return jsonify({"ok": True, "status": "paused"})

    @app.route("/api/bot/restart", methods=["POST"])
    def api_bot_restart():
        with _lock:
            _bot_control["action"] = "restart"
            _state["bot_status"] = "restarting"
        return jsonify({"ok": True, "status": "restarting"})

    # ── Position action endpoints ─────────────────────────────────────────
    @app.route("/api/position/stay", methods=["POST"])
    def api_position_stay():
        data = request.get_json(silent=True) or {}
        key  = data.get("key", "")
        if not key:
            return jsonify({"ok": False, "error": "missing key"}), 400
        with _lock:
            _position_actions[key] = "stay"
        return jsonify({"ok": True, "key": key, "action": "stay"})

    @app.route("/api/position/close", methods=["POST"])
    def api_position_close():
        data = request.get_json(silent=True) or {}
        key  = data.get("key", "")
        if not key:
            return jsonify({"ok": False, "error": "missing key"}), 400
        with _lock:
            _position_actions[key] = "close"
        return jsonify({"ok": True, "key": key, "action": "close"})

    def _run():
        import logging as _lg
        _lg.getLogger("werkzeug").setLevel(_lg.ERROR)  # silence werkzeug request logs
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=_run, daemon=True, name="dashboard")
    t.start()
    log.info("Dashboard running at http://localhost:%d", port)


def update_state(balance: float, positions: dict, feed, start_balance: float, start_time: float,
                 drift_balance: float = 0.0):
    """Called by bot after each snapshot cycle to refresh shared state."""
    prices = {}
    # Collect prices for all active symbols (handle both LONG keys and SHORT keys)
    for key, pos in positions.items():
        sym = pos.get("symbol", key)
        p = feed.last_price_for(sym)
        if p > 0:
            prices[sym] = p

    for sym in getattr(feed, "_state", {}):
        p = feed.last_price_for(sym)
        if p > 0:
            prices[sym] = p

    pos_snap = {}
    for key, pos in positions.items():
        is_short = pos.get("direction") == "short"
        sym      = pos.get("symbol", key)          # shorts store symbol; longs use key
        current  = prices.get(sym, pos["entry_price"])
        entry    = pos["entry_price"]

        if is_short:
            # P&L for short: profit when price falls
            pnl_pct  = (entry - current) / entry * 100 if entry else 0
            size_usdc = round(pos.get("usdc_size", 0), 4)
        else:
            pnl_pct   = (current - entry) / entry * 100 if entry else 0
            size_usdc = round(pos.get("usdc_spent", pos.get("usdc_size", 0)), 4)

        elapsed_min = (time.time() - pos["open_time"]) / 60
        pos_snap[key] = {
            "symbol":        sym,
            "direction":     "short" if is_short else "long",
            "entry_price":   round(entry, 8),
            "current_price": round(current, 8),
            "size_usdc":     size_usdc,
            "tp_price":      round(pos["tp_price"], 8),
            "sl_price":      round(pos["sl_price"], 8),
            "tp_pct":        round(pos["tp_pct"], 2),
            "sl_pct":        round(pos["sl_pct"], 2),
            "open_time":     pos["open_time"],
            "elapsed_min":   round(elapsed_min, 1),
            "regime":        pos.get("regime", "drift" if is_short else "—"),
            "score":         pos.get("score", 0),
            "trail_active":  pos.get("trail_active", False),
            "pnl_pct":       round(pnl_pct, 2),
        }

    with _lock:
        _state["balance"]       = round(balance, 4)
        _state["drift_balance"] = round(drift_balance, 4)
        _state["start_balance"] = round(start_balance, 4)
        _state["start_time"]    = start_time
        _state["positions"]     = pos_snap
        _state["prices"]        = {k: round(v, 8) for k, v in prices.items()}


def record_open(symbol: str, fill: dict, signal: dict, direction: str = "long"):
    """Record a trade entry event (LONG or SHORT)."""
    fp = fill.get("fill_price", 0)
    tp_pct = signal.get("tp_pct", 0)
    sl_pct = signal.get("sl_pct", 0)
    if direction == "short":
        tp = round(fp * (1 - tp_pct / 100), 8)
        sl = round(fp * (1 + sl_pct / 100), 8)
    else:
        tp = round(fp * (1 + tp_pct / 100), 8)
        sl = round(fp * (1 - sl_pct / 100), 8)
    event = {
        "ts":        datetime.now().strftime("%H:%M:%S"),
        "symbol":    symbol,
        "action":    "OPEN",
        "direction": direction,
        "entry":     round(fp, 8),
        "tp":        tp,
        "sl":        sl,
        "prob":      round(signal.get("prob", 0), 3),
        "regime":    signal.get("regime", "drift" if direction == "short" else "—"),
        "usdc":      round(fill.get("usdc_spent", fill.get("usdc_size", 0)), 4),
    }
    with _lock:
        _trades.appendleft(event)


def record_open_short(symbol: str, fill: dict, signal: dict):
    """Convenience wrapper for SHORT open events."""
    record_open(symbol, fill, signal, direction="short")


def record_close(symbol: str, fill: dict, pos: dict, reason: str, direction: str = "long"):
    """Record a trade exit event (LONG or SHORT)."""
    size_usdc = pos.get("usdc_spent", pos.get("usdc_size", 1))
    if direction == "short":
        pnl_usdc = fill.get("pnl_usdc", 0)
    else:
        pnl_usdc = fill.get("usdc_received", 0) - pos.get("usdc_spent", 0)
    entry    = pos.get("entry_price", 0)
    pnl_pct  = pnl_usdc / size_usdc * 100 if size_usdc else 0
    event = {
        "ts":        datetime.now().strftime("%H:%M:%S"),
        "symbol":    symbol,
        "action":    "CLOSE",
        "direction": direction,
        "entry":     round(entry, 8),
        "exit":      round(fill.get("fill_price", 0), 8),
        "pnl_usdc":  round(pnl_usdc, 4),
        "pnl_pct":   round(pnl_pct, 2),
        "reason":    reason,
        "duration":  round((time.time() - pos.get("open_time", time.time())) / 60, 1),
    }
    with _lock:
        _trades.appendleft(event)


def record_close_short(symbol: str, fill: dict, pos: dict, reason: str):
    """Convenience wrapper for SHORT close events."""
    record_close(symbol, fill, pos, reason, direction="short")


# ---------------------------------------------------------------------------
# Log handler — captures all bot logs into the ring buffer
# ---------------------------------------------------------------------------

class _DashboardHandler(logging.Handler):
    def emit(self, record):
        try:
            ts  = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
            lvl = record.levelname
            msg = record.getMessage()
            line = f"{ts} [{lvl}] {record.name.split('.')[-1]}: {msg}"
            with _lock:
                _log.appendleft(line)
        except Exception:
            pass


def log_handler() -> logging.Handler:
    """Return the log handler to install on the root logger."""
    h = _DashboardHandler()
    h.setLevel(logging.INFO)
    return h
