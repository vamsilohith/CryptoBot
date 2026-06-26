"""Tests for executor_drift — paper mode only (no network calls)."""

import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
import executor_drift


@pytest.fixture(autouse=True)
def reset_drift_balance(monkeypatch):
    """Each test starts with a clean $200 paper balance."""
    monkeypatch.setattr(config, "DRIFT_PAPER", True)
    monkeypatch.setattr(config, "CAPITAL_USDC", 200.0)
    executor_drift.reset_paper_balance()
    yield
    executor_drift.reset_paper_balance()


# ---------------------------------------------------------------------------
# SHORT — open
# ---------------------------------------------------------------------------

def test_paper_open_short_returns_fill():
    fill = executor_drift.open_short("PYTH", 10.0, 0.035)
    assert fill is not None
    assert fill["fill_price"] == pytest.approx(0.035)
    assert fill["usdc_size"] == pytest.approx(10.0)
    assert fill["market_index"] == 12   # PYTH Drift index


def test_paper_open_short_locks_margin():
    before = executor_drift.get_paper_balance()
    executor_drift.open_short("PYTH", 10.0, 0.035)
    after = executor_drift.get_paper_balance()
    assert after == pytest.approx(before - 10.0)


def test_paper_open_short_caps_at_95pct_of_balance():
    # Try to open larger than balance allows
    fill = executor_drift.open_short("PYTH", 5000.0, 0.035)
    assert fill is not None
    assert fill["usdc_size"] <= 200.0 * 0.95 + 0.01


# ---------------------------------------------------------------------------
# SHORT — close
# ---------------------------------------------------------------------------

def test_paper_close_short_profit():
    """Price falls 2% after open → positive P&L."""
    fill = executor_drift.open_short("PYTH", 10.0, 0.035)
    assert fill is not None
    pos = {"entry_price": fill["fill_price"], "usdc_size": fill["usdc_size"]}
    close_price = 0.035 * 0.98   # 2% drop
    result = executor_drift.close_short("PYTH", pos, close_price)
    assert result is not None
    assert result["pnl_usdc"] > 0


def test_paper_close_short_loss():
    """Price rises 2% after open → negative P&L."""
    fill = executor_drift.open_short("PYTH", 10.0, 0.035)
    pos = {"entry_price": fill["fill_price"], "usdc_size": fill["usdc_size"]}
    close_price = 0.035 * 1.02   # 2% rise
    result = executor_drift.close_short("PYTH", pos, close_price)
    assert result is not None
    assert result["pnl_usdc"] < 0


def test_paper_close_short_restores_balance():
    """Closing a short credits back margin + P&L."""
    start_bal = executor_drift.get_paper_balance()
    fill = executor_drift.open_short("PYTH", 10.0, 0.035)
    pos = {"entry_price": fill["fill_price"], "usdc_size": fill["usdc_size"]}
    result = executor_drift.close_short("PYTH", pos, 0.035)   # flat, only fees lost
    end_bal = executor_drift.get_paper_balance()
    # fees = 0.12% of 10 = $0.012
    assert end_bal == pytest.approx(start_bal - 0.012, abs=1e-6)


# ---------------------------------------------------------------------------
# LONG — open / close
# ---------------------------------------------------------------------------

def test_paper_open_long_returns_fill():
    fill = executor_drift.open_long("JTO", 10.0, 3.50)
    assert fill is not None
    assert fill["fill_price"] == pytest.approx(3.50)
    assert fill["usdc_size"] == pytest.approx(10.0)
    assert fill["market_index"] == 17   # JTO Drift index


def test_paper_close_long_profit():
    """Price rises 2% after open → positive P&L."""
    fill = executor_drift.open_long("JTO", 10.0, 3.50)
    pos = {"entry_price": fill["fill_price"], "usdc_size": fill["usdc_size"]}
    result = executor_drift.close_long("JTO", pos, 3.50 * 1.02)
    assert result is not None
    assert result["pnl_usdc"] > 0


# ---------------------------------------------------------------------------
# Fee helper
# ---------------------------------------------------------------------------

def test_estimate_fees_round_trip():
    """0.12% round-trip fee on $100 = $0.12."""
    fee = executor_drift.estimate_fees(100.0)
    assert fee == pytest.approx(0.12)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_insufficient_balance_returns_none():
    """Cannot open a short larger than 95% of balance."""
    # Drain balance to near zero first
    executor_drift._paper_usdc = 0.5
    fill = executor_drift.open_short("PYTH", 10.0, 0.035)
    assert fill is None


def test_unknown_symbol_has_no_market_index():
    """Symbol not in DRIFT_MARKET_INDEX returns None market_index but still opens in paper mode."""
    fill = executor_drift.open_short("UNKNOWN", 5.0, 1.0)
    # paper mode: fills regardless, market_index is None
    assert fill is not None
    assert fill["market_index"] is None


def test_reset_paper_balance():
    executor_drift.open_short("PYTH", 50.0, 0.035)
    executor_drift.reset_paper_balance()
    assert executor_drift.get_paper_balance() == pytest.approx(config.CAPITAL_USDC)
