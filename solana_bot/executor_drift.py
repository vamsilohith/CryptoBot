"""Drift Protocol perpetual futures executor — LONG and SHORT positions.

Paper mode (DRIFT_PAPER=true, default): fills are simulated locally.
  - open:  deducts full usdc_size from paper balance (margin locked)
  - close: credits back usdc_size + net_pnl (margin returned + P&L)
  - balance always reflects locked margin, so _print_snapshot is honest

Live mode (DRIFT_PAPER=false): uses driftpy SDK.
  Install:  pip install driftpy anchorpy

Why Drift over Jupiter spot for shorts:
  - Can open SHORT positions (profit when price falls)
  - 0.06% taker fee vs 0.25% Jupiter (4× cheaper, round-trip 0.12% vs 0.50%)
  - USDC-margined: no token balance needed
  - Supports PYTH, JTO, WIF, BONK, JUP, RAY, POPCAT, KMNO as perp markets
"""

import logging

import config

log = logging.getLogger("solana.executor_drift")

# ---------------------------------------------------------------------------
# Drift perp market indices (Protocol v2 mainnet, June 2026)
# Verify at: https://app.drift.trade/markets
# ---------------------------------------------------------------------------
DRIFT_MARKET_INDEX: dict[str, int] = {
    "SOL":    0,
    "BTC":    1,
    "ETH":    2,
    "BONK":   4,      # listed as 1MBONK — 1,000,000 BONK per contract unit
    "PYTH":   12,
    "JTO":    17,
    "WIF":    19,
    "JUP":    20,
    "RAY":    25,
    "DRIFT":  28,
    "KMNO":   30,
    "POPCAT": 32,
}

BONK_CONTRACT_SIZE = 1_000_000   # 1MBONK market: 1M BONK per contract

DRIFT_TAKER_FEE_PCT  = 0.06    # 0.06% per leg (taker)
DRIFT_ROUND_TRIP_PCT = DRIFT_TAKER_FEE_PCT * 2   # 0.12% total round-trip

# ---------------------------------------------------------------------------
# Paper-mode state — separate from Jupiter spot executor balance
# ---------------------------------------------------------------------------
_paper_usdc: float | None = None
_drift_client = None          # driftpy.DriftClient singleton (lazy)


def _paper_bal() -> float:
    global _paper_usdc
    if _paper_usdc is None:
        _paper_usdc = config.CAPITAL_USDC
    return _paper_usdc


def reset_paper_balance() -> None:
    """Reset to starting capital — used by tests."""
    global _paper_usdc
    _paper_usdc = config.CAPITAL_USDC


def get_paper_balance() -> float:
    """Current Drift paper-mode USDC balance (margin pool)."""
    return _paper_bal()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def open_short(symbol: str, usdc_size: float, price: float) -> dict | None:
    """Open a SHORT perpetual position on Drift.

    Returns: {fill_price, usdc_size, market_index} or None on failure.
    """
    if config.DRIFT_PAPER:
        return _paper_open_short(symbol, usdc_size, price)
    return _live_open_short(symbol, usdc_size, price)


def close_short(symbol: str, pos: dict, price: float) -> dict | None:
    """Close an open SHORT position on Drift.

    pos must contain {entry_price, usdc_size}.
    Returns: {fill_price, usdc_received, pnl_usdc} or None on failure.
    """
    if config.DRIFT_PAPER:
        return _paper_close_short(symbol, pos, price)
    return _live_close_short(symbol, pos, price)


def open_long(symbol: str, usdc_size: float, price: float) -> dict | None:
    """Open a LONG perpetual position on Drift (cheaper fees than Jupiter spot).

    Returns: {fill_price, usdc_size, market_index} or None on failure.
    """
    if config.DRIFT_PAPER:
        return _paper_open_long(symbol, usdc_size, price)
    return _live_open_long(symbol, usdc_size, price)


def close_long(symbol: str, pos: dict, price: float) -> dict | None:
    """Close an open LONG perp position on Drift."""
    if config.DRIFT_PAPER:
        return _paper_close_long(symbol, pos, price)
    return _live_close_long(symbol, pos, price)


def estimate_fees(usdc_size: float) -> float:
    """Round-trip fee for a Drift perp trade at given USDC notional."""
    return usdc_size * DRIFT_ROUND_TRIP_PCT / 100.0


# ---------------------------------------------------------------------------
# Paper mode — SHORT
# ---------------------------------------------------------------------------

def _paper_open_short(symbol: str, usdc_size: float, price: float) -> dict | None:
    global _paper_usdc
    bal = _paper_bal()
    usdc_size = min(usdc_size, bal * 0.95)
    if usdc_size < 1.0:
        log.warning("[DRIFT-PAPER] Insufficient balance %.2f USDC for SHORT %s", bal, symbol)
        return None
    # Lock full margin at open (returned + P&L at close)
    _paper_usdc = bal - usdc_size
    log.info("[DRIFT-PAPER] OPEN SHORT %s: %.2f USDC @ %.6f  (margin locked)",
             symbol, usdc_size, price)
    return {
        "fill_price":   price,
        "usdc_size":    usdc_size,
        "market_index": DRIFT_MARKET_INDEX.get(symbol),
    }


def _paper_close_short(symbol: str, pos: dict, price: float) -> dict | None:
    global _paper_usdc
    entry   = pos["entry_price"]
    size    = pos["usdc_size"]
    pnl_pct = (entry - price) / entry          # positive when price fell (profit)
    gross   = size * pnl_pct
    fees    = size * DRIFT_ROUND_TRIP_PCT / 100.0   # open + close fee
    net_pnl = gross - fees
    returned = size + net_pnl                  # margin back + net P&L
    _paper_usdc = (_paper_usdc or 0.0) + returned
    log.info("[DRIFT-PAPER] CLOSE SHORT %s: entry=%.6f exit=%.6f  PnL=%+.4f USDC (%+.2f%%)",
             symbol, entry, price, net_pnl, pnl_pct * 100)
    return {"fill_price": price, "usdc_received": returned, "pnl_usdc": net_pnl}


# ---------------------------------------------------------------------------
# Paper mode — LONG
# ---------------------------------------------------------------------------

def _paper_open_long(symbol: str, usdc_size: float, price: float) -> dict | None:
    global _paper_usdc
    bal = _paper_bal()
    usdc_size = min(usdc_size, bal * 0.95)
    if usdc_size < 1.0:
        log.warning("[DRIFT-PAPER] Insufficient balance %.2f USDC for LONG %s", bal, symbol)
        return None
    _paper_usdc = bal - usdc_size
    log.info("[DRIFT-PAPER] OPEN LONG %s: %.2f USDC @ %.6f  (margin locked)",
             symbol, usdc_size, price)
    return {
        "fill_price":   price,
        "usdc_size":    usdc_size,
        "market_index": DRIFT_MARKET_INDEX.get(symbol),
    }


def _paper_close_long(symbol: str, pos: dict, price: float) -> dict | None:
    global _paper_usdc
    entry   = pos["entry_price"]
    size    = pos["usdc_size"]
    pnl_pct = (price - entry) / entry
    gross   = size * pnl_pct
    fees    = size * DRIFT_ROUND_TRIP_PCT / 100.0
    net_pnl = gross - fees
    returned = size + net_pnl
    _paper_usdc = (_paper_usdc or 0.0) + returned
    log.info("[DRIFT-PAPER] CLOSE LONG %s: entry=%.6f exit=%.6f  PnL=%+.4f USDC",
             symbol, entry, price, net_pnl)
    return {"fill_price": price, "usdc_received": returned, "pnl_usdc": net_pnl}


# ---------------------------------------------------------------------------
# Live mode — driftpy
# ---------------------------------------------------------------------------

def _get_drift_client():
    """Lazily initialise DriftClient singleton. Raises on import failure."""
    global _drift_client
    if _drift_client is not None:
        return _drift_client
    try:
        import asyncio
        from driftpy.drift_client import DriftClient                       # type: ignore
        from driftpy.account_subscription_config import (                  # type: ignore
            AccountSubscriptionConfig,
        )
        from anchorpy import Provider, Wallet                              # type: ignore
        from solders.keypair import Keypair                                # type: ignore
        from solana.rpc.async_api import AsyncClient                       # type: ignore

        raw = _b58decode(config.WALLET_PRIVATE_KEY)
        kp  = Keypair.from_bytes(raw)
        rpc = AsyncClient(config.HELIUS_RPC_URL)
        provider = Provider(rpc, Wallet(kp))
        client   = DriftClient(
            provider,
            "mainnet",
            account_subscription=AccountSubscriptionConfig("cached"),
        )
        asyncio.get_event_loop().run_until_complete(client.subscribe())
        _drift_client = client
        log.info("Drift client connected — wallet %s", str(kp.pubkey()))
    except ImportError:
        log.error("driftpy not installed. Run: pip install driftpy anchorpy")
        raise
    except Exception as exc:
        log.error("Drift client init failed: %s", exc)
        raise
    return _drift_client


def _live_open_short(symbol: str, usdc_size: float, price: float) -> dict | None:
    market_idx = DRIFT_MARKET_INDEX.get(symbol)
    if market_idx is None:
        log.error("No Drift market index for %s — add it to DRIFT_MARKET_INDEX", symbol)
        return None
    try:
        import asyncio
        from driftpy.types import (                                        # type: ignore
            MarketType, PositionDirection, OrderType, OrderParams,
        )
        from driftpy.constants.numeric_constants import BASE_PRECISION    # type: ignore

        client   = _get_drift_client()
        base_amt = usdc_size / price
        if symbol == "BONK":
            base_amt /= BONK_CONTRACT_SIZE
        params = OrderParams(
            order_type        = OrderType.Market(),
            market_type       = MarketType.Perp(),
            direction         = PositionDirection.Short(),
            base_asset_amount = int(base_amt * BASE_PRECISION),
            market_index      = market_idx,
        )
        tx = asyncio.get_event_loop().run_until_complete(client.place_perp_order(params))
        log.info("DRIFT SHORT %s: %.2f USDC @ ~%.6f | tx=%s", symbol, usdc_size, price, tx)
        return {"fill_price": price, "usdc_size": usdc_size, "market_index": market_idx, "tx": tx}
    except Exception as exc:
        log.error("Drift open_short %s failed: %s", symbol, exc)
        return None


def _live_close_short(symbol: str, pos: dict, price: float) -> dict | None:
    market_idx = DRIFT_MARKET_INDEX.get(symbol)
    if market_idx is None:
        return None
    try:
        import asyncio
        from driftpy.types import MarketType                               # type: ignore

        client  = _get_drift_client()
        tx      = asyncio.get_event_loop().run_until_complete(
            client.close_position(market_idx, MarketType.Perp())
        )
        size    = pos["usdc_size"]
        net_pnl = size * (pos["entry_price"] - price) / pos["entry_price"] - estimate_fees(size)
        returned = size + net_pnl
        log.info("DRIFT CLOSE SHORT %s: exit=%.6f  PnL=%+.4f USDC | tx=%s",
                 symbol, price, net_pnl, tx)
        return {"fill_price": price, "usdc_received": returned, "pnl_usdc": net_pnl, "tx": tx}
    except Exception as exc:
        log.error("Drift close_short %s failed: %s", symbol, exc)
        return None


def _live_open_long(symbol: str, usdc_size: float, price: float) -> dict | None:
    market_idx = DRIFT_MARKET_INDEX.get(symbol)
    if market_idx is None:
        return None
    try:
        import asyncio
        from driftpy.types import (                                        # type: ignore
            MarketType, PositionDirection, OrderType, OrderParams,
        )
        from driftpy.constants.numeric_constants import BASE_PRECISION    # type: ignore

        client   = _get_drift_client()
        base_amt = usdc_size / price
        if symbol == "BONK":
            base_amt /= BONK_CONTRACT_SIZE
        params = OrderParams(
            order_type        = OrderType.Market(),
            market_type       = MarketType.Perp(),
            direction         = PositionDirection.Long(),
            base_asset_amount = int(base_amt * BASE_PRECISION),
            market_index      = market_idx,
        )
        tx = asyncio.get_event_loop().run_until_complete(client.place_perp_order(params))
        log.info("DRIFT LONG %s: %.2f USDC @ ~%.6f | tx=%s", symbol, usdc_size, price, tx)
        return {"fill_price": price, "usdc_size": usdc_size, "market_index": market_idx, "tx": tx}
    except Exception as exc:
        log.error("Drift open_long %s failed: %s", symbol, exc)
        return None


def _live_close_long(symbol: str, pos: dict, price: float) -> dict | None:
    market_idx = DRIFT_MARKET_INDEX.get(symbol)
    if market_idx is None:
        return None
    try:
        import asyncio
        from driftpy.types import MarketType                               # type: ignore

        client  = _get_drift_client()
        tx      = asyncio.get_event_loop().run_until_complete(
            client.close_position(market_idx, MarketType.Perp())
        )
        size    = pos["usdc_size"]
        net_pnl = size * (price - pos["entry_price"]) / pos["entry_price"] - estimate_fees(size)
        returned = size + net_pnl
        log.info("DRIFT CLOSE LONG %s: exit=%.6f  PnL=%+.4f USDC | tx=%s",
                 symbol, price, net_pnl, tx)
        return {"fill_price": price, "usdc_received": returned, "pnl_usdc": net_pnl, "tx": tx}
    except Exception as exc:
        log.error("Drift close_long %s failed: %s", symbol, exc)
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _b58decode(s: str) -> bytes:
    ALPHA = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n = 0
    for c in s:
        n = n * 58 + ALPHA.index(c)
    result = []
    while n > 0:
        result.append(n & 0xff)
        n >>= 8
    pad = len(s) - len(s.lstrip("1"))
    return bytes([0] * pad + result[::-1])
