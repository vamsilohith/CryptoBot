"""Shared strategy primitives — same interface as the Coinbase bot.

The live bot (main.py) and the backtester (backtest.py) both import this so
entry/exit decisions are always identical. The only difference from the
Coinbase version: estimate_fees() is sourced from the local Solana executor
(Jupiter fee model) rather than the Coinbase SDK wrapper.
"""

import config
import executor


def net_pnl(entry_price, base_size, price):
    """Realized net PnL (USDC) after round-trip fees if closed now at `price`."""
    gross = (price - entry_price) * base_size
    return gross - executor.estimate_fees(entry_price, price, base_size)


def init_trailing(pos):
    """Seed trailing-stop bookkeeping on a freshly opened position."""
    pos["high_water"]   = pos["entry_price"]
    pos["trail_active"] = False


def update_high_water(pos, high):
    """Raise the high-water mark and arm trailing once price clears the TP price.

    Arming at TP (not at fee coverage) ensures the trailing stop only activates
    after a full winner has been confirmed, then trails to capture additional upside.
    This matches the ml_backtest v2 logic that produced 100% WR on JTO.
    """
    if config.TRAIL_PCT <= 0:
        return
    if high > pos.get("high_water", pos["entry_price"]):
        pos["high_water"] = high
    if not pos.get("trail_active"):
        tp_price = pos.get("tp_price", float("inf"))
        if pos.get("high_water", 0) >= tp_price:
            pos["trail_active"] = True


def trail_stop_price(pos):
    """Current trailing-stop price, or None if trailing is off / not yet armed."""
    if config.TRAIL_PCT <= 0 or not pos.get("trail_active"):
        return None
    return pos["high_water"] * (1 - config.TRAIL_PCT / 100.0)


def trailing_hit(pos, price):
    """Update the high-water mark with `price`, then test trailing stop."""
    update_high_water(pos, price)
    stop = trail_stop_price(pos)
    return stop is not None and price <= stop


def price_exit_reason(pos, price):
    """Exit decision: SL first, then trailing (arms at TP), hard TP only when trailing disabled.

    When TRAIL_PCT > 0: hitting TP arms the trail and holds; exits when price
    falls TRAIL_PCT% below its peak — matching ml_backtest v2 logic that
    captures 2-4% per winner instead of the fixed 1.5% hard-exit.
    When TRAIL_PCT = 0: falls back to immediate hard exit at TP (safe default).
    """
    if price <= pos["sl_price"]:
        return "SL"
    if config.TRAIL_PCT > 0:
        # trailing_hit updates high_water; arms once price >= tp_price;
        # returns True only when price falls TRAIL_PCT% below the peak
        if trailing_hit(pos, price):
            return "TRAIL"
    else:
        # trailing disabled: hard exit at TP
        if price >= pos["tp_price"]:
            return "TP"
    return None


# ---------------------------------------------------------------------------
# SHORT direction helpers (mirror of LONG functions)
# ---------------------------------------------------------------------------

def update_low_water(pos: dict, price: float) -> None:
    """Track the intrabar minimum for the short trailing stop (mirrors update_high_water)."""
    if price < pos.get("low_water", float("inf")):
        pos["low_water"] = price
    if not pos.get("trail_active"):
        tp_price = pos.get("tp_price", 0.0)
        if tp_price > 0 and pos.get("low_water", float("inf")) <= tp_price:
            pos["trail_active"] = True


def short_trail_stop_price(pos: dict) -> float | None:
    """Trailing stop for a short: a price ABOVE the low-water mark.

    Returns None when trailing is disabled or not yet armed.
    """
    if config.TRAIL_PCT <= 0 or not pos.get("trail_active"):
        return None
    lw = pos.get("low_water", pos["entry_price"])
    return lw * (1 + config.TRAIL_PCT / 100.0)


def price_exit_reason_short(pos: dict, price: float, bar_low: float) -> str | None:
    """Exit decision for a SHORT position.

    TP  — bar touched or passed through tp_price (price fell far enough).
    SL  — current price rose to or above sl_price.
    TRAIL — trailing stop triggered (price rose above low_water + TRAIL_PCT%).
    """
    # TP: price fell to or below the target
    if bar_low > 0 and bar_low <= pos["tp_price"]:
        return "TP"
    # SL: price rose back above the stop-loss
    if price >= pos["sl_price"]:
        return "SL"
    # Trailing stop (arms after TP target reached)
    if pos.get("trail_active"):
        stop = short_trail_stop_price(pos)
        if stop is not None and price >= stop:
            return "TRAIL"
    return None
