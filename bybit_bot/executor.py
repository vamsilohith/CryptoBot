"""Drift Protocol perpetual futures executor — LONG and SHORT.

Paper mode (DRIFT_PAPER=true, default):
  Fills are simulated locally. Balance is tracked in memory.
  Open  → deducts usdc_size (margin locked)
  Close → returns margin + net P&L

Live mode (DRIFT_PAPER=false):
  Uses driftpy SDK to place real orders on Drift Protocol.
  Install: pip install driftpy anchorpy

Fees: 0.06% taker per leg → 0.12% round trip (4× cheaper than Jupiter 0.5%)
"""
import logging
import config
from drift_markets import MARKETS, get_market_index

log = logging.getLogger("drift.executor")

TAKER_FEE_PCT  = 0.06
ROUND_TRIP_PCT = TAKER_FEE_PCT * 2   # 0.12%

BONK_CONTRACT_SIZE = 1_000_000   # 1MBONK: 1M BONK per contract unit

# ── paper mode state ──────────────────────────────────────────────────────────
_paper_usdc: float | None = None
_drift_client = None


def _paper_bal() -> float:
    global _paper_usdc
    if _paper_usdc is None:
        _paper_usdc = config.CAPITAL_USDC
    return _paper_usdc


def reset_paper_balance():
    global _paper_usdc
    _paper_usdc = config.CAPITAL_USDC


def get_balance() -> float:
    """Current USDC balance (paper or live)."""
    if config.DRIFT_PAPER:
        return _paper_bal()
    return _live_balance()


# ── public API ────────────────────────────────────────────────────────────────

def open_long(symbol: str, usdc_size: float, price: float,
              tp_pct: float = 0, sl_pct: float = 0) -> dict | None:
    """Open a LONG perpetual position on Drift.

    Returns: {fill_price, usdc_size, market_index, direction} or None.
    Note: Drift perps don't support native TP/SL bracket orders via driftpy —
    position management is done in main.py by monitoring price.
    """
    if get_market_index(symbol) is None:
        log.error("open_long: %s not listed on Drift", symbol)
        return None
    if config.DRIFT_PAPER:
        return _paper_open("long", symbol, usdc_size, price)
    return _live_open("long", symbol, usdc_size, price)


def open_short(symbol: str, usdc_size: float, price: float,
               tp_pct: float = 0, sl_pct: float = 0) -> dict | None:
    """Open a SHORT perpetual position on Drift."""
    if get_market_index(symbol) is None:
        log.error("open_short: %s not listed on Drift", symbol)
        return None
    if config.DRIFT_PAPER:
        return _paper_open("short", symbol, usdc_size, price)
    return _live_open("short", symbol, usdc_size, price)


def close_position(symbol: str, direction: str, pos: dict, price: float) -> dict | None:
    """Close a position (long or short) on Drift."""
    if config.DRIFT_PAPER:
        return _paper_close(direction, symbol, pos, price)
    return _live_close(symbol, pos, price)


# Internal registry used by cycle_engine via close_by_symbol
_open_positions: dict[str, dict] = {}


def register_position(symbol: str, pos_dict: dict):
    """Called by AsyncTrader after a successful open."""
    _open_positions[symbol] = pos_dict


def close_by_symbol(symbol: str) -> dict | None:
    """Close a position by symbol without the caller needing the pos dict."""
    pos = _open_positions.pop(symbol, None)
    if pos is None:
        log.warning("close_by_symbol: no tracked position for %s", symbol)
        return None
    price = pos.get("last_price", pos.get("entry_price", 0.0))
    return close_position(symbol, pos["direction"], pos, price)


def estimate_fees(usdc_size: float) -> float:
    return usdc_size * ROUND_TRIP_PCT / 100.0


# ── paper mode ────────────────────────────────────────────────────────────────

def _paper_open(direction: str, symbol: str, usdc_size: float, price: float) -> dict | None:
    global _paper_usdc
    bal       = _paper_bal()
    usdc_size = min(usdc_size, bal * 0.95)
    if usdc_size < 1.0:
        log.warning("[PAPER] Insufficient balance $%.2f for %s %s", bal, direction.upper(), symbol)
        return None
    _paper_usdc = bal - usdc_size
    log.info("[PAPER] OPEN %s %s: $%.2f @ %.6f  (balance $%.2f -> $%.2f)",
             direction.upper(), symbol, usdc_size, price, bal, _paper_usdc)
    return {
        "fill_price":   price,
        "usdc_size":    usdc_size,
        "market_index": get_market_index(symbol),
        "direction":    direction,
    }


def _paper_close(direction: str, symbol: str, pos: dict, price: float) -> dict | None:
    global _paper_usdc
    entry  = pos["entry_price"]
    size   = pos["usdc_size"]

    if direction == "long":
        pnl_pct = (price - entry) / entry
    else:
        pnl_pct = (entry - price) / entry

    gross    = size * pnl_pct
    fees     = estimate_fees(size)
    net_pnl  = gross - fees
    returned = size + net_pnl
    _paper_usdc = (_paper_usdc or 0.0) + returned

    log.info("[PAPER] CLOSE %s %s: entry=%.6f exit=%.6f  PnL=%+.4f USDC (%+.2f%%)  bal=$%.2f",
             direction.upper(), symbol, entry, price, net_pnl, pnl_pct * 100, _paper_usdc)
    return {"fill_price": price, "pnl_usdc": net_pnl, "usdc_received": returned}


# ── live mode (driftpy) ───────────────────────────────────────────────────────

def _get_client():
    global _drift_client
    if _drift_client is not None:
        return _drift_client
    try:
        import asyncio
        from driftpy.drift_client import DriftClient
        from driftpy.account_subscription_config import AccountSubscriptionConfig
        from anchorpy import Provider, Wallet
        from solders.keypair import Keypair
        from solana.rpc.async_api import AsyncClient

        raw      = _b58decode(config.WALLET_PRIVATE_KEY)
        kp       = Keypair.from_bytes(raw)
        rpc      = AsyncClient(config.HELIUS_RPC_URL)
        provider = Provider(rpc, Wallet(kp))
        client   = DriftClient(provider, "mainnet",
                               account_subscription=AccountSubscriptionConfig("cached"))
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


def _live_balance() -> float:
    try:
        client = _get_client()
        import asyncio
        user = asyncio.get_event_loop().run_until_complete(client.get_user())
        # equity in USDC (6 decimals)
        return float(user.get_total_collateral()) / 1e6
    except Exception as exc:
        log.error("live balance error: %s", exc)
        return 0.0


def _live_open(direction: str, symbol: str, usdc_size: float, price: float) -> dict | None:
    market_idx = get_market_index(symbol)
    try:
        import asyncio
        from driftpy.types import MarketType, PositionDirection, OrderType, OrderParams
        from driftpy.constants.numeric_constants import BASE_PRECISION

        client   = _get_client()
        base_amt = usdc_size / price
        if symbol == "BONK":
            base_amt /= BONK_CONTRACT_SIZE

        dir_obj = PositionDirection.Long() if direction == "long" else PositionDirection.Short()
        params  = OrderParams(
            order_type        = OrderType.Market(),
            market_type       = MarketType.Perp(),
            direction         = dir_obj,
            base_asset_amount = int(base_amt * BASE_PRECISION),
            market_index      = market_idx,
        )
        tx = asyncio.get_event_loop().run_until_complete(client.place_perp_order(params))
        log.info("DRIFT %s %s: $%.2f @ %.6f | tx=%s", direction.upper(), symbol, usdc_size, price, tx)
        return {"fill_price": price, "usdc_size": usdc_size,
                "market_index": market_idx, "direction": direction, "tx": tx}
    except Exception as exc:
        log.error("live open_%s %s failed: %s", direction, symbol, exc)
        return None


def _live_close(symbol: str, pos: dict, price: float) -> dict | None:
    market_idx = get_market_index(symbol)
    try:
        import asyncio
        from driftpy.types import MarketType

        client  = _get_client()
        tx      = asyncio.get_event_loop().run_until_complete(
            client.close_position(market_idx, MarketType.Perp())
        )
        direction = pos.get("direction", "long")
        size    = pos["usdc_size"]
        entry   = pos["entry_price"]
        if direction == "long":
            pnl_pct = (price - entry) / entry
        else:
            pnl_pct = (entry - price) / entry
        net_pnl  = size * pnl_pct - estimate_fees(size)
        returned = size + net_pnl
        log.info("DRIFT CLOSE %s: exit=%.6f PnL=%+.4f USDC | tx=%s", symbol, price, net_pnl, tx)
        return {"fill_price": price, "pnl_usdc": net_pnl, "usdc_received": returned, "tx": tx}
    except Exception as exc:
        log.error("live close %s failed: %s", symbol, exc)
        return None


# ── helpers ───────────────────────────────────────────────────────────────────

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
