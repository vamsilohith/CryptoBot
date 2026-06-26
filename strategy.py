"""Shared strategy primitives so the live bot (main.py) and the backtester
(backtest.py) make IDENTICAL entry/exit decisions — no logic drift.

All functions are pure over a position dict + price(s). A position dict needs
at least: entry_price, base_size, tp_price, sl_price, high_water, trail_active.
"""

import config
import executor


def net_pnl(entry_price, base_size, price):
    """Realized net PnL (after round-trip fees) if closed now at `price`."""
    gross = (price - entry_price) * base_size
    return gross - executor.estimate_fees(entry_price, price, base_size)


def init_trailing(pos):
    """Seed the trailing-stop bookkeeping on a freshly opened position."""
    pos["high_water"] = pos["entry_price"]
    pos["trail_active"] = False


def update_high_water(pos, high):
    """Raise the high-water mark and arm trailing once the trade has cleared
    round-trip fees (so a fresh position is never trailed straight into a loss)."""
    if config.TRAIL_PCT <= 0:
        return
    if high > pos.get("high_water", pos["entry_price"]):
        pos["high_water"] = high
    if not pos.get("trail_active"):
        activation = pos["entry_price"] * (1 + config.ROUND_TRIP_FEE_PCT / 100.0)
        if pos.get("high_water", pos["entry_price"]) >= activation:
            pos["trail_active"] = True


def trail_stop_price(pos):
    """Current trailing-stop price, or None if trailing is off / not yet armed."""
    if config.TRAIL_PCT <= 0 or not pos.get("trail_active"):
        return None
    return pos["high_water"] * (1 - config.TRAIL_PCT / 100.0)


def trailing_hit(pos, price):
    """Tick-style trailing check: update the high-water with `price`, then test it."""
    update_high_water(pos, price)
    stop = trail_stop_price(pos)
    return stop is not None and price <= stop


def price_exit_reason(pos, price):
    """Tick-style exit decision: fixed TP ceiling, then trailing stop, then SL."""
    if price >= pos["tp_price"]:
        return "TP"
    if trailing_hit(pos, price):
        return "TRAIL"
    if price <= pos["sl_price"]:
        return "SL"
    return None
