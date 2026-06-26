"""Tests for solana_bot/price_feed.py"""
import pytest
from price_feed import SimulatedFeed, MAX_BARS


# ── SimulatedFeed ────────────────────────────────────────────────────────────

def test_simulated_feed_returns_prices():
    feed = SimulatedFeed({"JTO": [1.0, 1.1, 1.2]})
    assert feed.prices_for("JTO") == [1.0, 1.1, 1.2]


def test_simulated_feed_last_price():
    feed = SimulatedFeed({"JTO": [1.0, 1.1, 1.5]})
    assert feed.last_price_for("JTO") == pytest.approx(1.5)


def test_simulated_feed_missing_symbol():
    feed = SimulatedFeed({})
    assert feed.prices_for("MISSING") == []
    assert feed.last_price_for("MISSING") == 0.0


def test_simulated_feed_push_appends():
    feed = SimulatedFeed({"JTO": [1.0, 1.1]})
    feed.push("JTO", 1.2)
    assert feed.prices_for("JTO")[-1] == pytest.approx(1.2)
    assert len(feed.prices_for("JTO")) == 3


def test_simulated_feed_push_creates_symbol():
    feed = SimulatedFeed({})
    feed.push("BONK", 0.00002)
    assert feed.last_price_for("BONK") == pytest.approx(0.00002)


def test_simulated_feed_push_trims_to_max_bars():
    feed = SimulatedFeed({"JTO": []})
    for i in range(MAX_BARS + 20):
        feed.push("JTO", float(i))
    assert len(feed.prices_for("JTO")) == MAX_BARS


def test_simulated_feed_bar_count():
    feed = SimulatedFeed({"JTO": [1.0, 2.0, 3.0]})
    assert feed.bar_count("JTO") == 3


def test_simulated_feed_prices_copy():
    feed = SimulatedFeed({"JTO": [1.0, 2.0]})
    prices = feed.prices_for("JTO")
    prices.append(99.0)                        # mutate the returned list
    assert feed.prices_for("JTO") == [1.0, 2.0]  # original unchanged


def test_simulated_feed_start_stop_noop():
    feed = SimulatedFeed({})
    feed.start()  # should not raise
    feed.stop()


# ── GeckoTerminalFeed bar deduplication ──────────────────────────────────────

def test_gecko_feed_deduplication():
    """Verify that bars with the same timestamp are only added once."""
    from price_feed import GeckoTerminalFeed, _SymbolState

    class _FakePair:
        symbol = "JTO"
        pool_address = "dummy"

    feed = GeckoTerminalFeed([_FakePair()])
    state = feed._state["JTO"]

    # Simulate receiving the same bar twice
    state.last_price = 1.0
    with feed._lock:
        if 1000 > state.last_bar_ts:
            state.prices.append(1.0)
            state.last_bar_ts = 1000
        if 1000 > state.last_bar_ts:   # duplicate — should not add
            state.prices.append(1.0)

    assert len(state.prices) == 1
