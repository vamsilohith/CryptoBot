"""Tests for solana_bot/main.py (paper mode, SimulatedFeed, no network)."""
import time
import pytest
import config
import executor
from main import SolanaBot
from pairs import PairConfig
from price_feed import SimulatedFeed


@pytest.fixture(autouse=True)
def paper_setup(monkeypatch):
    monkeypatch.setenv("SOLANA_PAPER", "true")
    monkeypatch.setenv("SOLANA_CAPITAL", "500")
    monkeypatch.setenv("SOLANA_TRADE_SIZE", "100")
    monkeypatch.setenv("SOLANA_MAX_CONCURRENT", "2")
    monkeypatch.setenv("SOLANA_MAX_HOLD_MINUTES", "15")
    monkeypatch.setenv("SOLANA_MIN_SCORE", "1")   # low so tests can force trades
    monkeypatch.setenv("SOLANA_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("SOLANA_TRAIL_PCT", "0.0")  # disable trailing so TP exits immediately
    config.reload()
    executor.reset_paper_balance()
    yield
    config.reload()


def _pair(symbol):
    return PairConfig(symbol=symbol, mint=f"mint_{symbol}", decimals=9, pool_address="pool")


def _strong_uptrend():
    return [100 + i * 0.6 for i in range(100)]


def _bot(symbols=None):
    syms = symbols or ["JTO", "BONK"]
    pairs = [_pair(s) for s in syms]
    feed  = SimulatedFeed({p.symbol: _strong_uptrend() for p in pairs})
    return SolanaBot(feed=feed, pairs=pairs), feed


# ── Scan opens positions ──────────────────────────────────────────────────────

def test_scan_opens_position_on_buy_signal(monkeypatch):
    bot, feed = _bot(["JTO"])
    monkeypatch.setattr("scorer.score", lambda *a, **kw: {
        "action": "BUY", "score": 9, "confidence": 80,
        "tp_pct": 2.0, "sl_pct": 0.7, "regime": "trending",
        "breakdown": {}, "atr_pct": 0.5, "indicators": {},
    })
    bot._scan()
    assert "JTO" in bot._positions


def test_scan_skips_when_max_concurrent_reached(monkeypatch):
    bot, feed = _bot(["JTO", "BONK"])
    monkeypatch.setattr(config, "MAX_CONCURRENT", 1)
    monkeypatch.setattr("scorer.score", lambda *a, **kw: {
        "action": "BUY", "score": 9, "confidence": 80,
        "tp_pct": 2.0, "sl_pct": 0.7, "regime": "trending",
        "breakdown": {}, "atr_pct": 0.5, "indicators": {},
    })
    bot._scan()
    assert len(bot._positions) == 1


def test_scan_skips_wait_signal(monkeypatch):
    bot, feed = _bot(["JTO"])
    # Bot uses ml_scorer.predict(), not scorer.score; mock the ML layer to return
    # a below-threshold probability so _ml_signal() returns None.
    monkeypatch.setattr("ml_scorer.predict", lambda *a, **kw: 0.30)
    bot._scan()
    assert len(bot._positions) == 0


# ── Position management ───────────────────────────────────────────────────────

def test_manage_positions_closes_on_tp(monkeypatch):
    bot, feed = _bot(["JTO"])
    # Manually inject a position
    bot._positions["JTO"] = {
        "pair":        _pair("JTO"),
        "entry_price": 1.0,
        "base_size":   100.0,
        "usdc_spent":  100.0,
        "tp_price":    1.02,
        "sl_price":    0.97,
        "open_time":   time.time(),
        "high_water":  1.0,
        "trail_active": False,
    }
    # Set current price above TP
    feed._prices["JTO"] = [1.03]
    bot._manage_positions()
    assert "JTO" not in bot._positions


def test_manage_positions_closes_on_sl(monkeypatch):
    bot, feed = _bot(["JTO"])
    bot._positions["JTO"] = {
        "pair":        _pair("JTO"),
        "entry_price": 1.0,
        "base_size":   100.0,
        "usdc_spent":  100.0,
        "tp_price":    1.05,
        "sl_price":    0.97,
        "open_time":   time.time(),
        "high_water":  1.0,
        "trail_active": False,
    }
    feed._prices["JTO"] = [0.96]
    bot._manage_positions()
    assert "JTO" not in bot._positions


def test_manage_positions_closes_on_time_stop():
    bot, feed = _bot(["JTO"])
    bot._positions["JTO"] = {
        "pair":        _pair("JTO"),
        "entry_price": 1.0,
        "base_size":   100.0,
        "usdc_spent":  100.0,
        "tp_price":    1.10,
        "sl_price":    0.90,
        "open_time":   time.time() - (config.MAX_HOLD_MINUTES + 1) * 60,
        "high_water":  1.0,
        "trail_active": False,
    }
    feed._prices["JTO"] = [1.02]
    bot._manage_positions()
    assert "JTO" not in bot._positions


# ── Cooldown ──────────────────────────────────────────────────────────────────

def test_cooldown_set_after_sl(monkeypatch):
    monkeypatch.setattr(config, "COOLDOWN_SECONDS", 90)
    bot, feed = _bot(["JTO"])
    bot._positions["JTO"] = {
        "pair":        _pair("JTO"),
        "entry_price": 1.0,
        "base_size":   100.0,
        "usdc_spent":  100.0,
        "tp_price":    1.05,
        "sl_price":    0.97,
        "open_time":   time.time(),
        "high_water":  1.0,
        "trail_active": False,
    }
    feed._prices["JTO"] = [0.96]
    bot._manage_positions()
    assert bot._cooldown_until.get("JTO", 0) > time.time()


def test_cooldown_blocks_re_entry(monkeypatch):
    bot, feed = _bot(["JTO"])
    bot._cooldown_until["JTO"] = time.time() + 9999   # locked out
    monkeypatch.setattr("scorer.score", lambda *a, **kw: {
        "action": "BUY", "score": 9, "confidence": 80,
        "tp_pct": 2.0, "sl_pct": 0.7, "regime": "trending",
        "breakdown": {}, "atr_pct": 0.5, "indicators": {},
    })
    bot._scan()
    assert "JTO" not in bot._positions


# ── Balance guard ─────────────────────────────────────────────────────────────

def test_no_open_when_balance_too_low(monkeypatch):
    # Drain the paper balance to near zero first
    executor.reset_paper_balance()
    pair = _pair("JTO")
    feed = SimulatedFeed({"JTO": _strong_uptrend()})
    # Force balance close to zero by directly setting internal state
    import executor as _exec
    _exec._paper_usdc = 0.50   # 50 cents — below 1 USDC minimum

    bot, _ = _bot(["JTO"])
    monkeypatch.setattr("scorer.score", lambda *a, **kw: {
        "action": "BUY", "score": 9, "confidence": 80,
        "tp_pct": 2.0, "sl_pct": 0.7, "regime": "trending",
        "breakdown": {}, "atr_pct": 0.5, "indicators": {},
    })
    bot._scan()
    assert "JTO" not in bot._positions
