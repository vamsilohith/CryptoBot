"""Dashboard server for the Bybit bot — Flask on port 8080.

State is pushed in by main.py; browser polls /api/state, /api/trades, /api/log.
Also exposes bot control endpoints and position action endpoints.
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
    "watchlist":     [],       # [{symbol, threshold, auc}]
    "trade_count":   0,
    "bot_status":    "starting",
    "discovery_log": [],       # last 5 discovery scan summaries
}
_trades: deque = deque(maxlen=200)
_log:    deque = deque(maxlen=300)
_lock   = threading.Lock()

_bot_control: dict     = {"action": None}
_position_actions: dict = {}
_webhook_queue: deque  = deque(maxlen=20)


# ── bot control ───────────────────────────────────────────────────────────────

def get_bot_control() -> str | None:
    with _lock:
        action = _bot_control["action"]
        _bot_control["action"] = None
        return action


def pop_position_actions() -> dict:
    with _lock:
        result = dict(_position_actions)
        _position_actions.clear()
    return result


def set_bot_status(status: str):
    with _lock:
        _state["bot_status"] = status


def set_start_balance(balance: float, start_time: float):
    with _lock:
        _state["start_balance"] = round(balance, 4)
        _state["balance"]       = round(balance, 4)   # avoid -100% P&L during loading
        _state["start_time"]    = start_time


def add_log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    with _lock:
        _log.appendleft(f"{ts} [INFO] main: {msg}")


def log_discovery_start():
    add_log("Discovery scan started...")


def update_watchlist(symbols: list[str], thresholds: dict):
    with _lock:
        _state["watchlist"] = [
            {"symbol": s, "threshold": round(thresholds.get(s, 0.55), 3)}
            for s in symbols
        ]


# ── state update (called by main loop every second) ──────────────────────────

def update_state(balance: float, positions: dict, prices: dict):
    pos_snap = {}
    for key, pos in positions.items():
        sym       = pos.get("symbol", key)
        current   = prices.get(sym, pos["entry_price"])
        entry     = pos["entry_price"]
        direction = pos.get("direction", "long")
        if direction == "short":
            pnl_pct = (entry - current) / entry * 100 if entry else 0
        else:
            pnl_pct = (current - entry) / entry * 100 if entry else 0
        pnl_usdc  = pos.get("usdc_size", 0) * pnl_pct / 100
        elapsed   = (time.time() - pos.get("open_time", time.time())) / 60
        pos_snap[key] = {
            "symbol":        sym,
            "direction":     direction,
            "entry_price":   round(entry, 8),
            "current_price": round(current, 8),
            "usdc_size":     round(pos.get("usdc_size", 0), 4),
            "tp_price":      round(pos.get("tp_price", 0), 8),
            "sl_price":      round(pos.get("sl_price", 0), 8),
            "tp_pct":        round(pos.get("tp_pct", 0), 2),
            "sl_pct":        round(pos.get("sl_pct", 0), 2),
            "pnl_pct":       round(pnl_pct, 2),
            "pnl_usdc":      round(pnl_usdc, 4),
            "elapsed_min":   round(elapsed, 1),
            "prob":          round(pos.get("prob", 0), 3),
        }

    with _lock:
        _state["balance"]   = round(balance, 4)
        _state["positions"] = pos_snap
        _state["prices"]    = {k: round(v, 8) for k, v in prices.items()}


# ── trade recording ───────────────────────────────────────────────────────────

def record_open(symbol: str, fill: dict, prob: float, tp_pct: float, sl_pct: float):
    fp = fill.get("fill_price", 0)
    event = {
        "ts":        datetime.now().strftime("%H:%M:%S"),
        "symbol":    symbol,
        "action":    "OPEN",
        "direction": fill.get("direction", "long"),
        "entry":     round(fp, 8),
        "tp":        round(fill.get("tp_price", 0), 8),
        "sl":        round(fill.get("sl_price", 0), 8),
        "prob":      round(prob, 3),
        "usdc":      round(fill.get("usdc_size", 0), 4),
    }
    with _lock:
        _trades.appendleft(event)


def record_close(symbol: str, fill: dict, pos: dict, reason: str, pnl_usdc: float):
    size_usdc = pos.get("usdc_size", 1)
    pnl_pct   = pnl_usdc / size_usdc * 100 if size_usdc else 0
    event = {
        "ts":       datetime.now().strftime("%H:%M:%S"),
        "symbol":   symbol,
        "action":   "CLOSE",
        "direction": pos.get("direction", "long"),
        "entry":    round(pos.get("entry_price", 0), 8),
        "exit":     round(fill.get("fill_price", 0), 8),
        "pnl_usdc": round(pnl_usdc, 4),
        "pnl_pct":  round(pnl_pct, 2),
        "reason":   reason,
        "duration": round((time.time() - pos.get("open_time", time.time())) / 60, 1),
    }
    with _lock:
        _trades.appendleft(event)


# ── Flask server ──────────────────────────────────────────────────────────────

log = logging.getLogger("bybit.dashboard")


def start(port: int = 8080, paper: bool = True):
    try:
        from flask import Flask, jsonify, send_from_directory, request
        import os
    except ImportError:
        log.warning("Flask not installed — dashboard disabled (pip install flask)")
        return

    with _lock:
        _state["mode"] = "PAPER" if paper else "LIVE"
        _state["bot_status"] = "running"

    app  = Flask(__name__)
    _dir = os.path.dirname(__file__)

    @app.route("/")
    def index():
        return send_from_directory(_dir, "dashboard.html")

    @app.route("/api/state")
    def api_state():
        with _lock:
            snap = dict(_state)
            snap["elapsed_h"]   = round((time.time() - snap["start_time"]) / 3600, 2)
            # Total equity = free cash + locked margin in open positions + unrealized P&L
            open_equity = sum(
                p.get("usdc_size", 0) + p.get("pnl_usdc", 0)
                for p in snap["positions"].values()
            )
            total_equity        = snap["balance"] + open_equity
            snap["balance"]     = round(total_equity, 4)   # show equity not free cash
            snap["pnl"]         = round(total_equity - snap["start_balance"], 4)
            snap["pnl_pct"]     = round(snap["pnl"] / snap["start_balance"] * 100
                                        if snap["start_balance"] else 0, 2)
            snap["trade_count"] = sum(1 for t in _trades if t.get("action") == "CLOSE")
            snap["server_time"] = datetime.now().strftime("%H:%M:%S")
        return jsonify(snap)

    @app.route("/api/trades")
    def api_trades():
        with _lock:
            return jsonify([t for t in _trades if t.get("action") == "CLOSE"])

    @app.route("/api/log")
    def api_log():
        with _lock:
            return jsonify(list(_log))

    # ── bot control ───────────────────────────────────────────────────────────
    @app.route("/api/bot/start", methods=["POST"])
    def api_bot_start():
        with _lock:
            _bot_control["action"] = "start"
            _state["bot_status"]   = "running"
        return jsonify({"ok": True})

    @app.route("/api/bot/stop", methods=["POST"])
    def api_bot_stop():
        with _lock:
            _bot_control["action"] = "stop"
            _state["bot_status"]   = "stopped"
        return jsonify({"ok": True})

    @app.route("/api/bot/pause", methods=["POST"])
    def api_bot_pause():
        with _lock:
            _bot_control["action"] = "pause"
            _state["bot_status"]   = "paused"
        return jsonify({"ok": True})

    @app.route("/api/bot/restart", methods=["POST"])
    def api_bot_restart():
        with _lock:
            _bot_control["action"] = "restart"
            _state["bot_status"]   = "restarting"
        return jsonify({"ok": True})

    # ── position actions ──────────────────────────────────────────────────────
    @app.route("/api/position/stay", methods=["POST"])
    def api_position_stay():
        data = request.get_json(silent=True) or {}
        key  = data.get("key", "")
        if not key:
            return jsonify({"ok": False, "error": "missing key"}), 400
        with _lock:
            _position_actions[key] = "stay"
        return jsonify({"ok": True, "key": key})

    @app.route("/api/position/close", methods=["POST"])
    def api_position_close():
        data = request.get_json(silent=True) or {}
        key  = data.get("key", "")
        if not key:
            return jsonify({"ok": False, "error": "missing key"}), 400
        with _lock:
            _position_actions[key] = "close"
        return jsonify({"ok": True, "key": key})

    def _run():
        import logging as _lg
        _lg.getLogger("werkzeug").setLevel(_lg.ERROR)
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=_run, daemon=True, name="dashboard")
    t.start()
    log.info("Dashboard at http://localhost:%d", port)


# ── log handler ───────────────────────────────────────────────────────────────

class _Handler(logging.Handler):
    def emit(self, record):
        try:
            ts   = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
            line = f"{ts} [{record.levelname}] {record.name.split('.')[-1]}: {record.getMessage()}"
            with _lock:
                _log.appendleft(line)
        except Exception:
            pass


def log_handler() -> logging.Handler:
    h = _Handler()
    h.setLevel(logging.INFO)
    return h
