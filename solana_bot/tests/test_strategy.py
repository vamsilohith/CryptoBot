"""Tests for solana_bot/strategy.py"""
import os
import pytest
import config
import strategy as st


def _pos(entry=1.0, base_size=100.0, tp=1.05, sl=0.97):
    p = {
        "entry_price": entry,
        "base_size":   base_size,
        "tp_price":    tp,
        "sl_price":    sl,
        "high_water":  entry,
        "trail_active": False,
    }
    st.init_trailing(p)
    return p


# ── net_pnl ─────────────────────────────────────────────────────────────────

def test_net_pnl_profitable_trade():
    p = _pos(entry=1.0, base_size=100.0)
    pnl = st.net_pnl(1.0, 100.0, 1.05)
    assert pnl > 0


def test_net_pnl_losing_trade():
    p = _pos(entry=1.0, base_size=100.0)
    pnl = st.net_pnl(1.0, 100.0, 0.95)
    assert pnl < 0


def test_net_pnl_break_even_around_fees():
    # At exactly round-trip fees the pnl should be near zero
    fee_move = config.ROUND_TRIP_FEE_PCT / 100.0
    exit_price = 1.0 * (1 + fee_move)
    pnl = st.net_pnl(1.0, 100.0, exit_price)
    # Should be close to zero (might be slightly negative due to slippage budget)
    assert abs(pnl) < 1.5


# ── price_exit_reason ────────────────────────────────────────────────────────

def test_tp_hit(monkeypatch):
    # Tests the TRAIL_PCT=0 fallback: when trailing is disabled, TP exits immediately.
    monkeypatch.setattr(config, "TRAIL_PCT", 0.0)
    p = _pos(entry=1.0, tp=1.05, sl=0.97)
    assert st.price_exit_reason(p, 1.05) == "TP"
    assert st.price_exit_reason(p, 1.10) == "TP"


def test_sl_hit():
    p = _pos(entry=1.0, tp=1.05, sl=0.97)
    assert st.price_exit_reason(p, 0.97) == "SL"
    assert st.price_exit_reason(p, 0.90) == "SL"


def test_no_exit_in_between():
    p = _pos(entry=1.0, tp=1.05, sl=0.97)
    assert st.price_exit_reason(p, 1.02) is None


def test_tp_arms_trail_not_hard_exit(monkeypatch):
    # When TRAIL_PCT > 0: hitting TP price arms the trail but does NOT close the position.
    # The position stays open to capture additional upside — matching backtest v2 logic.
    monkeypatch.setattr(config, "TRAIL_PCT", 0.3)
    p = _pos(entry=1.0, tp=1.05, sl=0.97)
    result = st.price_exit_reason(p, 1.05)
    assert result is None          # position stays open
    assert p["trail_active"]       # trail is now armed


def test_trail_fires_after_peak_then_pullback(monkeypatch):
    # Price hits TP, continues to a new peak, then pulls back 0.3% → TRAIL fires.
    monkeypatch.setattr(config, "TRAIL_PCT", 0.3)
    p = _pos(entry=1.0, tp=1.05, sl=0.97)
    # Drive price through TP to a higher peak
    st.price_exit_reason(p, 1.10)        # arms trail, high_water=1.10
    assert p["trail_active"]
    # Price falls 0.3% below 1.10 → trail stop = 1.10 * 0.997 = 1.0967
    assert st.price_exit_reason(p, 1.10 * (1 - 0.003)) == "TRAIL"


# ── trailing stop ────────────────────────────────────────────────────────────

def test_trailing_not_active_initially(monkeypatch):
    monkeypatch.setattr(config, "TRAIL_PCT", 1.0)
    monkeypatch.setattr(config, "ROUND_TRIP_FEE_PCT", 0.5)
    p = _pos(entry=1.0)
    assert not p["trail_active"]


def test_trailing_arms_after_fee_cleared(monkeypatch):
    monkeypatch.setattr(config, "TRAIL_PCT", 1.0)
    monkeypatch.setattr(config, "ROUND_TRIP_FEE_PCT", 0.5)
    p = _pos(entry=1.0, tp=1.05)
    # Trail arms once price clears the TP price (v2 logic: arm at TP, not at fee coverage)
    st.update_high_water(p, 1.06)   # 1.06 > tp=1.05 → arms trail
    assert p["trail_active"]


def test_trailing_stop_fires(monkeypatch):
    monkeypatch.setattr(config, "TRAIL_PCT", 1.0)
    monkeypatch.setattr(config, "ROUND_TRIP_FEE_PCT", 0.5)
    p = _pos(entry=1.0, tp=1.05, sl=0.5)
    # Arm the trail by pushing price above TP
    st.update_high_water(p, 1.08)   # 1.08 >= tp=1.05 → trail_active=True
    assert p["trail_active"]
    # Price drops 1% below the 1.08 peak → trail stop at 1.08 * 0.99 = 1.0692
    trail_price = 1.08 * (1 - 0.01)
    assert st.price_exit_reason(p, trail_price) == "TRAIL"


def test_trailing_disabled_when_trail_pct_zero(monkeypatch):
    monkeypatch.setattr(config, "TRAIL_PCT", 0.0)
    p = _pos(entry=1.0, tp=2.0, sl=0.5)
    st.update_high_water(p, 1.50)
    assert st.trail_stop_price(p) is None
    assert st.price_exit_reason(p, 1.40) is None


# ── init_trailing ─────────────────────────────────────────────────────────────

def test_init_trailing_seeds_high_water():
    p = _pos(entry=2.5)
    assert p["high_water"]   == pytest.approx(2.5)
    assert p["trail_active"] is False
