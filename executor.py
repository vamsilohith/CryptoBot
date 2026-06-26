"""Order execution for the NEXUS SCALPER bot.

Two modes:
  * PAPER (config.PAPER=true, default): fills are simulated locally so the
    full bot can run with no API keys and no real money.
  * LIVE/SANDBOX: orders go to Coinbase Advanced Trade through the official
    coinbase-advanced-py SDK. The live path is hardened for real money:
      - the entry limit buy is confirmed FILLED (using the real average fill
        price and size) before a position is ever reported, so an order that
        does not fill never becomes a phantom position;
      - take-profit and stop-loss are placed together as one exchange-side
        bracket order, so the position stays protected even if this process
        crashes or the machine loses power.

The SDK client is created lazily so the module imports cleanly before
API keys are configured.
"""

import logging
import math
import time
import uuid
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import config

log = logging.getLogger("nexus.executor")

def fee_rate():
    """Effective per-side fee as a fraction (reflects order type + any
    Coinbase One rebate). Read dynamically so config changes take effect."""
    return config.EFFECTIVE_FEE_PCT / 100.0

# How long to wait for a live limit order to fill before giving up, and how
# often to re-check. Kept short because the entry limit sits at/above the ask.
ORDER_FILL_TIMEOUT_SECONDS = 8.0
ORDER_POLL_INTERVAL_SECONDS = 0.5
_TERMINAL_STATUSES = ("FILLED", "CANCELLED", "EXPIRED", "FAILED")

_client = None

# Paper-mode wallet state
_paper_usdc = None


def _get_client():
    """Create the Coinbase REST client on first use (live/sandbox only)."""
    global _client
    if _client is None:
        from coinbase.rest import RESTClient

        kwargs = {
            "api_key": config.COINBASE_API_KEY_NAME,
            "api_secret": config.COINBASE_PRIVATE_KEY,
        }
        if config.SANDBOX:
            kwargs["base_url"] = config.REST_URL.replace("https://", "")
        _client = RESTClient(**kwargs)
    return _client


def reset_client():
    """Drop the cached client (used by tests and after key changes)."""
    global _client, _paper_usdc
    _client = None
    _paper_usdc = None


def _field(obj, name, default=None):
    """Read a field from SDK responses that may be objects or dicts."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def round_to_increment(size, increment):
    """Round a size DOWN to the product's base increment (e.g. 0.00000001)."""
    size_d = Decimal(str(size))
    inc_d = Decimal(str(increment))
    if inc_d <= 0:
        return float(size_d)
    return float((size_d / inc_d).to_integral_value(rounding=ROUND_DOWN) * inc_d)


def _price_decimals(price):
    """Decimal places that keep ~6 significant figures for a given price."""
    p = abs(float(price))
    if p <= 0:
        return 2
    return max(2, 5 - math.floor(math.log10(p)))


def round_price(price, quote_increment=None):
    """Round a price to the product's quote increment, or to ~6 significant
    figures when it is unknown (paper mode).

    A flat 2-decimal round silently collapses sub-dollar pairs: XLM at
    $0.1900 and an exit at $0.1855 both become 0.19, so entry == exit and
    every trade realizes only the fee. Rounding per magnitude/increment keeps
    real price moves visible.
    """
    price = float(price)
    if quote_increment:
        inc = Decimal(str(quote_increment))
        if inc > 0:
            steps = (Decimal(str(price)) / inc).quantize(Decimal(1),
                                                          rounding=ROUND_HALF_UP)
            return float(steps * inc)
    return round(price, _price_decimals(price))


def _unique_order_id(prefix):
    return f"nexus_{prefix}_{uuid.uuid4().hex[:12]}"


def estimate_fees(entry_price, exit_price, base_size):
    """Estimated round-trip maker fees in USD."""
    return (entry_price * base_size + exit_price * base_size) * fee_rate()


# ---------------------------------------------------------------------------
# Live order helpers
# ---------------------------------------------------------------------------

def _order_result(response):
    """Extract (success, order_id, error) from a CreateOrderResponse."""
    success = _field(response, "success")
    success_resp = _field(response, "success_response")
    order_id = _field(success_resp, "order_id") if success_resp is not None else None
    if not order_id:
        order_id = _field(response, "order_id")
    error = _field(response, "error_response")
    if success is None:
        success = order_id is not None
    return bool(success), order_id, error


def _order_snapshot(order_id):
    """Fetch the current Order for an id, or None on any API error."""
    try:
        response = _get_client().get_order(order_id)
        return _field(response, "order")
    except Exception:
        log.warning("get_order(%s) failed", order_id)
        return None


def _fill_info(snapshot):
    """Parse (status, filled_size, avg_price) from an Order snapshot."""
    status = _field(snapshot, "status", "") or ""
    try:
        status = str(status).upper()
    except Exception:
        status = ""

    def _num(name):
        try:
            return float(_field(snapshot, name, 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    return status, _num("filled_size"), _num("average_filled_price")


def _poll_until_filled(order_id, timeout=None):
    """Poll get_order until the order is terminal or the timeout elapses.

    Returns the last snapshot seen (which may still be OPEN/partial at timeout).
    """
    if timeout is None:
        timeout = ORDER_FILL_TIMEOUT_SECONDS
    deadline = time.time() + timeout
    snapshot = _order_snapshot(order_id)
    while time.time() < deadline:
        status, _, _ = _fill_info(snapshot)
        if status in _TERMINAL_STATUSES:
            return snapshot
        time.sleep(ORDER_POLL_INTERVAL_SECONDS)
        snapshot = _order_snapshot(order_id)
    return snapshot


def _safe_cancel(order_ids):
    """Best-effort cancel; an order may already be filled/gone."""
    ids = [o for o in (order_ids or []) if o]
    if not ids:
        return
    try:
        _get_client().cancel_orders(order_ids=ids)
    except Exception:
        log.warning("cancel_orders(%s) failed (may already be filled)", ids)


def _arm_bracket(pair, base_size, tp_price, sl_price):
    """Place an exchange-side TP/SL bracket sell. Returns its order id or None."""
    try:
        response = _get_client().trigger_bracket_order_gtc_sell(
            client_order_id=_unique_order_id("bracket"),
            product_id=pair,
            base_size=str(base_size),
            limit_price=str(tp_price),
            stop_trigger_price=str(sl_price),
        )
    except Exception:
        log.exception("trigger_bracket_order_gtc_sell failed for %s", pair)
        return None
    ok, order_id, error = _order_result(response)
    if not ok or not order_id:
        log.error("Bracket order rejected for %s: %s", pair, error)
        return None
    return order_id


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_usdc_balance():
    """Available USDC (or USD) balance. Paper mode uses a simulated wallet."""
    global _paper_usdc
    if config.PAPER:
        if _paper_usdc is None:
            _paper_usdc = config.CAPITAL
        return _paper_usdc
    try:
        client = _get_client()
        response = client.get_accounts()
        accounts = _field(response, "accounts", []) or []
        for account in accounts:
            currency = _field(account, "currency", "")
            if currency in ("USDC", "USD"):
                available = _field(account, "available_balance", {}) or {}
                value = _field(available, "value", 0)
                return float(value)
        return 0.0
    except Exception:
        log.exception("Failed to fetch USDC balance")
        return 0.0


def open_trade(pair, usdc_amount, tp_pct, sl_pct, market_price=None):
    """Open a position with a limit buy and arm exchange-side protection.

    Returns a position dict {entry_price, base_size, tp_price, sl_price,
    order_id, bracket_order_id, usdc_spent, opened_at} or None on failure.
    In paper mode `market_price` (the latest tick) is used as the ask.
    """
    try:
        if config.PAPER:
            return _open_trade_paper(pair, usdc_amount, tp_pct, sl_pct, market_price)
        return _open_trade_live(pair, usdc_amount, tp_pct, sl_pct)
    except Exception:
        log.exception("open_trade failed for %s", pair)
        return None


def _open_trade_paper(pair, usdc_amount, tp_pct, sl_pct, market_price):
    global _paper_usdc
    if market_price is None:
        raise ValueError("paper mode requires market_price")
    ask = float(market_price)
    limit_price = round_price(ask * 1.0001)
    base_size = round_to_increment(usdc_amount / limit_price, "0.00000001")
    if base_size <= 0:
        raise ValueError(f"Trade size {usdc_amount} too small")

    if _paper_usdc is None:
        _paper_usdc = config.CAPITAL
    cost = base_size * limit_price
    fee = cost * fee_rate()
    if cost + fee > _paper_usdc + 1e-9:
        raise ValueError(
            f"Insufficient paper balance: need {cost + fee:.2f}, "
            f"have {_paper_usdc:.2f}"
        )
    _paper_usdc -= cost + fee

    position = {
        "entry_price": limit_price,
        "base_size": base_size,
        "tp_price": limit_price * (1 + tp_pct / 100.0),
        "sl_price": limit_price * (1 - sl_pct / 100.0),
        "order_id": _unique_order_id("buy"),
        "bracket_order_id": None,
        "quote_increment": None,
        "usdc_spent": base_size * limit_price,
        "opened_at": time.time(),
    }
    log.info("OPEN(paper) %s size=%s entry=%s tp=%s sl=%s", pair,
             base_size, limit_price, position["tp_price"], position["sl_price"])
    return position


def _open_trade_live(pair, usdc_amount, tp_pct, sl_pct):
    client = _get_client()

    # 1. Current bid/ask and the product's size increment
    book = client.get_best_bid_ask(product_ids=[pair])
    pricebooks = _field(book, "pricebooks", []) or []
    asks = _field(pricebooks[0], "asks", []) if pricebooks else []
    bids = _field(pricebooks[0], "bids", []) if pricebooks else []
    if not asks:
        raise RuntimeError(f"No ask price available for {pair}")
    ask = float(_field(asks[0], "price"))
    bid = float(_field(bids[0], "price")) if bids else ask

    # Skip thin books: a wide spread can trip the stop-loss before price moves.
    mid = (ask + bid) / 2.0
    spread_pct = ((ask - bid) / mid * 100.0) if mid > 0 else 0.0
    if spread_pct > config.MAX_SPREAD_PCT:
        log.info("Skip %s: spread %.3f%% exceeds max %.3f%%",
                 pair, spread_pct, config.MAX_SPREAD_PCT)
        return None

    product = client.get_product(pair)
    base_increment = _field(product, "base_increment", "0.00000001")
    quote_increment = _field(product, "quote_increment", None)

    # 2. Limit just above the ask: fills fast, still posts as a limit order
    limit_price = round_price(ask * 1.0001, quote_increment)
    base_size = round_to_increment(usdc_amount / limit_price, base_increment)
    if base_size <= 0:
        raise ValueError(
            f"Trade size {usdc_amount} too small for increment {base_increment}"
        )

    # 3. Place the entry order
    response = client.limit_order_gtc_buy(
        client_order_id=_unique_order_id("buy"),
        product_id=pair,
        base_size=str(base_size),
        limit_price=str(limit_price),
    )
    ok, entry_order_id, error = _order_result(response)
    if not ok or not entry_order_id:
        raise RuntimeError(f"Entry order rejected for {pair}: {error}")

    # 4. Confirm the fill — never report a position that did not fill
    snapshot = _poll_until_filled(entry_order_id)
    status, filled_size, avg_price = _fill_info(snapshot)
    if filled_size <= 0:
        _safe_cancel([entry_order_id])
        raise RuntimeError(
            f"Entry order {entry_order_id} did not fill (status={status}); cancelled"
        )
    if status != "FILLED":
        # Partial fill: cancel the unfilled remainder, keep what we got
        _safe_cancel([entry_order_id])
        log.warning("Partial entry fill %.8f of %.8f for %s",
                    filled_size, base_size, pair)

    entry_price = avg_price if avg_price > 0 else limit_price
    filled_size = round_to_increment(filled_size, base_increment)

    # 5. Arm exchange-side protection (single TP/SL bracket on the filled size)
    tp_price = round_price(entry_price * (1 + tp_pct / 100.0), quote_increment)
    sl_price = round_price(entry_price * (1 - sl_pct / 100.0), quote_increment)
    bracket_order_id = _arm_bracket(pair, filled_size, tp_price, sl_price)
    if bracket_order_id is None:
        # Could not protect the position — flatten it immediately rather than
        # leave it exposed with no stop-loss.
        log.error("Could not arm protective bracket for %s; flattening", pair)
        close_trade(pair, filled_size, entry_price, "NO_PROTECTION",
                    entry_price=entry_price, open_order_ids=[entry_order_id],
                    quote_increment=quote_increment)
        return None

    position = {
        "entry_price": entry_price,
        "base_size": filled_size,
        "tp_price": tp_price,
        "sl_price": sl_price,
        "order_id": entry_order_id,
        "bracket_order_id": bracket_order_id,
        "quote_increment": quote_increment,
        "usdc_spent": filled_size * entry_price,
        "opened_at": time.time(),
    }
    log.info("OPEN %s size=%s entry=%s tp=%s sl=%s bracket=%s",
             pair, filled_size, entry_price, tp_price, sl_price, bracket_order_id)
    return position


def poll_close(position):
    """LIVE only: report PnL once the exchange-side bracket has closed out.

    Returns:
      * {"pnl", "exit_price", "reason"} when the bracket has FILLED,
      * {"reason": "UNPROTECTED"} if the bracket vanished (cancelled/expired/
        failed) and the position is now naked — the caller should force-close,
      * None while the position is still open, or always in paper mode (main.py
        drives paper-mode TP/SL from ticks instead).
    """
    if config.PAPER:
        return None
    bracket_id = position.get("bracket_order_id")
    if not bracket_id:
        return None
    snapshot = _order_snapshot(bracket_id)
    if snapshot is None:
        return None  # transient API hiccup; re-check next tick
    status, filled_size, avg_price = _fill_info(snapshot)
    if status == "FILLED" and filled_size > 0:
        entry_price = position["entry_price"]
        exit_price = avg_price if avg_price > 0 else entry_price
        reason = "TP" if exit_price >= entry_price else "SL"
        gross = (exit_price - entry_price) * filled_size
        pnl = gross - estimate_fees(entry_price, exit_price, filled_size)
        log.info("BRACKET CLOSE reason=%s exit=%.2f pnl=%.2f", reason, exit_price, pnl)
        return {"pnl": pnl, "exit_price": exit_price, "reason": reason}
    if status in ("CANCELLED", "EXPIRED", "FAILED"):
        log.warning("Protective bracket %s is %s; position is unprotected",
                    bracket_id, status)
        return {"reason": "UNPROTECTED"}
    return None


def close_trade(pair, base_size, current_price, reason, entry_price=None,
                open_order_ids=None, quote_increment=None):
    """Force-close a position with a marketable limit sell just below the bid.

    Used for paper-mode exits and for live emergencies (shutdown, lost
    protection). Cancels any resting orders first, confirms the sell fill when
    possible, and returns realized PnL net of estimated round-trip fees, or
    None on failure.
    """
    global _paper_usdc
    try:
        exit_price = round_price(float(current_price) * 0.9999, quote_increment)

        if config.PAPER:
            if _paper_usdc is None:
                _paper_usdc = config.CAPITAL
            proceeds = base_size * exit_price
            fee = proceeds * fee_rate()
            _paper_usdc += proceeds - fee
        else:
            _safe_cancel(open_order_ids)
            response = _get_client().limit_order_gtc_sell(
                client_order_id=_unique_order_id("sell"),
                product_id=pair,
                base_size=str(base_size),
                limit_price=str(exit_price),
            )
            ok, sell_order_id, error = _order_result(response)
            if not ok:
                log.error("Exit order rejected for %s: %s", pair, error)
            elif sell_order_id:
                snapshot = _poll_until_filled(sell_order_id)
                status, _, avg_price = _fill_info(snapshot)
                if avg_price > 0:
                    exit_price = avg_price
                if status != "FILLED":
                    log.warning("Exit order %s not fully filled (status=%s)",
                                sell_order_id, status)

        pnl = None
        if entry_price is not None:
            gross = (exit_price - entry_price) * base_size
            pnl = gross - estimate_fees(entry_price, exit_price, base_size)
        log.info("CLOSE %s reason=%s exit=%.2f pnl=%s", pair, reason, exit_price,
                 f"{pnl:.2f}" if pnl is not None else "n/a")
        return pnl
    except Exception:
        log.exception("close_trade failed for %s", pair)
        return None
