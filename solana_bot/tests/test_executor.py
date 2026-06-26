"""Tests for solana_bot/executor.py (paper mode only — no network calls)."""
import os
import pytest
import config
import executor
from price_feed import SimulatedFeed
from pairs import PairConfig


@pytest.fixture(autouse=True)
def paper_mode(monkeypatch):
    monkeypatch.setenv("SOLANA_PAPER", "true")
    monkeypatch.setenv("SOLANA_CAPITAL", "200")
    monkeypatch.setenv("SOLANA_TRADE_SIZE", "50")
    monkeypatch.setenv("SOLANA_FEE_PCT", "0.25")
    monkeypatch.setenv("SOLANA_SLIPPAGE_BPS", "50")
    config.reload()
    executor.reset_paper_balance()
    yield
    config.reload()


def _pair(symbol="JTO"):
    return PairConfig(symbol=symbol, mint="dummy_mint", decimals=9, pool_address="dummy_pool")


def _feed(symbol="JTO", price=2.5):
    return SimulatedFeed({symbol: [price] * 5})


# ── Balance ──────────────────────────────────────────────────────────────────

def test_initial_balance_equals_capital():
    assert executor.get_usdc_balance() == pytest.approx(200.0)


def test_balance_decreases_after_open():
    pair = _pair()
    feed = _feed()
    executor.open_trade(pair, 50.0, feed)
    assert executor.get_usdc_balance() < 200.0


def test_balance_recovers_after_close():
    pair = _pair()
    feed = _feed(price=2.5)
    fill = executor.open_trade(pair, 50.0, feed)
    assert fill is not None
    executor.close_trade(pair, fill["token_amount"], feed)
    # After round trip, balance should be close to start minus fees
    bal = executor.get_usdc_balance()
    assert 180.0 < bal < 200.0   # fees consumed, but didn't lose everything


# ── Paper open ───────────────────────────────────────────────────────────────

def test_paper_open_returns_fill():
    pair = _pair()
    feed = _feed(price=3.0)
    fill = executor.open_trade(pair, 50.0, feed)
    assert fill is not None
    assert fill["fill_price"] > 3.0          # includes slippage
    assert fill["token_amount"] > 0
    assert fill["usdc_spent"] == pytest.approx(50.0)


def test_paper_open_no_price_returns_none():
    pair = _pair()
    feed = SimulatedFeed({"JTO": []})
    fill = executor.open_trade(pair, 50.0, feed)
    assert fill is None


def test_paper_open_insufficient_balance():
    pair = _pair()
    feed = _feed(price=1.0)
    executor.reset_paper_balance()
    # Drain balance first
    for _ in range(5):
        executor.open_trade(pair, 50.0, feed)
    fill = executor.open_trade(pair, 50.0, feed)
    # Either returns None or a very small fill when balance is near zero
    if fill is not None:
        assert fill["usdc_spent"] < 5.0


# ── Paper close ──────────────────────────────────────────────────────────────

def test_paper_close_returns_fill():
    pair = _pair()
    feed = _feed(price=2.0)
    open_fill = executor.open_trade(pair, 50.0, feed)
    close_fill = executor.close_trade(pair, open_fill["token_amount"], feed)
    assert close_fill is not None
    assert close_fill["fill_price"] < 2.0    # includes sell slippage
    assert close_fill["usdc_received"] > 0


def test_paper_close_no_price_returns_none():
    pair = _pair()
    feed = SimulatedFeed({"JTO": []})
    fill = executor.close_trade(pair, 10.0, feed)
    assert fill is None


# ── estimate_fees ─────────────────────────────────────────────────────────────

def test_estimate_fees_positive():
    fee = executor.estimate_fees(1.0, 1.05, 100.0)
    assert fee > 0


def test_estimate_fees_scales_with_size():
    small = executor.estimate_fees(1.0, 1.0, 10.0)
    large = executor.estimate_fees(1.0, 1.0, 100.0)
    assert large == pytest.approx(small * 10, rel=1e-6)


def test_estimate_fees_round_trip_pct():
    # For a flat trade (entry=exit=1.0), fee should approximate ROUND_TRIP_FEE_PCT
    notional = 100.0
    fee = executor.estimate_fees(1.0, 1.0, notional)
    expected_min = notional * (config.ROUND_TRIP_FEE_PCT / 100.0)
    assert fee >= expected_min * 0.9


# ── reset_paper_balance ───────────────────────────────────────────────────────

def test_reset_restores_capital():
    pair = _pair()
    feed = _feed(price=1.0)
    executor.open_trade(pair, 50.0, feed)
    executor.reset_paper_balance()
    assert executor.get_usdc_balance() == pytest.approx(config.CAPITAL_USDC)
