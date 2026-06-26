"""Configuration for the NEXUS SCALPER Coinbase Advanced Trade bot.

Loads settings from a .env file (via python-dotenv) into module-level
constants. Call ``reload()`` to re-read the environment (used by tests).
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Sandbox / live endpoints
SANDBOX_REST_URL = "https://api-sandbox.coinbase.com"
LIVE_REST_URL = "https://api.coinbase.com"
SANDBOX_WS_URL = "wss://advanced-trade-ws-sandbox.coinbase.com"
LIVE_WS_URL = "wss://advanced-trade-ws.coinbase.com"

# Coinbase Advanced Trade spot fees, entry tier (< $10K 30-day volume).
# These are defaults; reload() recomputes the EFFECTIVE rate from order type
# and any Coinbase One rebate. Round trip = entry fee + exit fee.

# Default universe scanned when PAIRS is not set in .env. Liquid Coinbase USD
# spot pairs so the bot always has several markets to find a setup in.
DEFAULT_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "DOGE-USD", "AVAX-USD",
    "LINK-USD", "LTC-USD", "ADA-USD", "DOT-USD", "BCH-USD", "UNI-USD",
    "AAVE-USD", "XLM-USD", "ATOM-USD", "ETC-USD",
]


def _parse_pairs(raw):
    return [p.strip().upper() for p in raw.split(",") if p.strip()]


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def reload() -> None:
    """(Re)load all settings from the current environment."""
    global COINBASE_API_KEY_NAME, COINBASE_PRIVATE_KEY
    global SANDBOX, PAPER, CAPITAL, PROFIT_TARGET, SESSION_HOURS, MIN_SCORE
    global PAIR, PAIRS, MAX_CONCURRENT, MAX_HOLD_MINUTES, COOLDOWN_SECONDS
    global MAX_SPREAD_PCT, TRAIL_PCT, SLIPPAGE_PCT
    global MAKER_FEE_PCT, TAKER_FEE_PCT, FEE_REBATE_PCT, ORDER_TYPE
    global EFFECTIVE_FEE_PCT, ROUND_TRIP_FEE_PCT
    global REGIME_VOLATILE_ATR, REGIME_TRENDING_ATR, REGIME_TRENDING_EMA
    global REST_URL, WS_URL

    COINBASE_API_KEY_NAME = os.getenv("COINBASE_API_KEY_NAME", "").strip()
    # .env stores the EC key on one line with literal \n sequences
    COINBASE_PRIVATE_KEY = (
        os.getenv("COINBASE_PRIVATE_KEY", "").strip().strip('"').replace("\\n", "\n")
    )

    SANDBOX = _get_bool("SANDBOX", True)
    PAPER = _get_bool("PAPER", True)
    CAPITAL = _get_float("CAPITAL", 500.0)
    PROFIT_TARGET = _get_float("PROFIT_TARGET", 300.0)
    SESSION_HOURS = _get_int("SESSION_HOURS", 7)
    MIN_SCORE = _get_int("MIN_SCORE", 6)

    # Pairs to scan. PAIRS (comma-separated) wins; else a single PAIR; else the
    # default universe. PAIR stays as the first pair for backward compatibility.
    raw_pairs = os.getenv("PAIRS", "").strip()
    if raw_pairs:
        PAIRS = _parse_pairs(raw_pairs)
    elif os.getenv("PAIR", "").strip():
        PAIRS = [os.getenv("PAIR").strip().upper()]
    else:
        PAIRS = list(DEFAULT_PAIRS)
    PAIR = PAIRS[0]

    MAX_CONCURRENT = max(1, _get_int("MAX_CONCURRENT", 3))
    MAX_HOLD_MINUTES = _get_int("MAX_HOLD_MINUTES", 15)
    # After closing a pair, wait this long before re-entering it — stops the
    # bot from immediately re-buying into the same move it just got stopped out of.
    COOLDOWN_SECONDS = _get_int("COOLDOWN_SECONDS", 60)
    # Trailing stop: once a trade is net-positive (cleared round-trip fees), the
    # stop trails TRAIL_PCT below the high-water price so winners can run past
    # the fixed TP. 0 = off (fixed TP/SL only).
    TRAIL_PCT = _get_float("TRAIL_PCT", 0.0)
    # Live entries are skipped when the bid/ask spread (% of mid) exceeds this.
    # Thin coins (XLM, DOT) can have spreads that eat a 0.7% stop on their own.
    MAX_SPREAD_PCT = _get_float("MAX_SPREAD_PCT", 0.25)
    # Per-fill slippage assumed by the BACKTESTER (paper/live ignore this). Keeps
    # backtests honest: real fills are slightly worse than the candle price.
    SLIPPAGE_PCT = _get_float("SLIPPAGE_PCT", 0.05)

    # --- Fees ---------------------------------------------------------------
    # ORDER_TYPE: "taker" = marketable limit (fast/guaranteed fill, 0.60%);
    #             "maker"  = post_only resting limit (0.40%, may not fill).
    # FEE_REBATE_PCT: Coinbase One rebates 25% of Advanced spot fees -> set 25.
    MAKER_FEE_PCT = _get_float("MAKER_FEE_PCT", 0.40)
    TAKER_FEE_PCT = _get_float("TAKER_FEE_PCT", 0.60)
    FEE_REBATE_PCT = _get_float("FEE_REBATE_PCT", 0.0)
    ORDER_TYPE = (os.getenv("ORDER_TYPE", "taker").strip().lower() or "taker")
    _base_fee = MAKER_FEE_PCT if ORDER_TYPE == "maker" else TAKER_FEE_PCT
    EFFECTIVE_FEE_PCT = _base_fee * (1 - FEE_REBATE_PCT / 100.0)
    ROUND_TRIP_FEE_PCT = EFFECTIVE_FEE_PCT * 2

    # Regime sensitivity (per-minute ATR % of price). Lower = the bot treats
    # smaller moves as tradable (more trades). The dashboard "Sensitivity"
    # control writes these. Defaults match the original conservative tuning.
    REGIME_VOLATILE_ATR = _get_float("REGIME_VOLATILE_ATR", 0.8)
    REGIME_TRENDING_ATR = _get_float("REGIME_TRENDING_ATR", 0.4)
    REGIME_TRENDING_EMA = _get_float("REGIME_TRENDING_EMA", 0.15)

    if SANDBOX:
        REST_URL = SANDBOX_REST_URL
        WS_URL = SANDBOX_WS_URL
    else:
        REST_URL = LIVE_REST_URL
        WS_URL = LIVE_WS_URL


def validate() -> None:
    """Raise ValueError if live-trading credentials are missing.

    Paper mode simulates fills locally and needs no API keys.
    """
    if PAPER:
        return
    placeholder = "your-org-id"
    if not COINBASE_API_KEY_NAME or placeholder in COINBASE_API_KEY_NAME:
        raise ValueError(
            "COINBASE_API_KEY_NAME is empty or a placeholder. "
            "Set it in .env, or set PAPER=true to run without keys."
        )
    # CDP keys come as PEM (ECDSA, "-----BEGIN ...") or raw base64 (Ed25519)
    if not COINBASE_PRIVATE_KEY or "..." in COINBASE_PRIVATE_KEY:
        raise ValueError(
            "COINBASE_PRIVATE_KEY is empty or a placeholder. Paste the PEM "
            "(ECDSA) or base64 (Ed25519) key from portal.cdp.coinbase.com, "
            "or set PAPER=true to run without keys."
        )
    if "BEGIN" not in COINBASE_PRIVATE_KEY and len(COINBASE_PRIVATE_KEY) < 40:
        raise ValueError(
            "COINBASE_PRIVATE_KEY does not look like a PEM or base64 private key."
        )
    if CAPITAL <= 0:
        raise ValueError("CAPITAL must be > 0")
    if MIN_SCORE < 0 or MIN_SCORE > 11:
        raise ValueError("MIN_SCORE must be between 0 and 11")


reload()
