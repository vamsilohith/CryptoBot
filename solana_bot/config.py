"""Configuration for the Solana mid-cap momentum bot.

Loads settings from a .env file (same parent .env as the Coinbase bot, but
uses SOLANA_ prefixed keys so both bots coexist). Call reload() in tests.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _list(name: str, default: list) -> list:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


def reload() -> None:
    global HELIUS_RPC_URL, WALLET_PRIVATE_KEY, PAPER
    global CAPITAL_USDC, TRADE_SIZE_USDC, MAX_CONCURRENT, MAX_HOLD_MINUTES
    global MIN_SCORE, TRAIL_PCT, COOLDOWN_SECONDS
    global COMPOUND_PCT, MIN_TRADE_USDC
    global SLIPPAGE_BPS, SLIPPAGE_PCT
    global MAKER_FEE_PCT, EFFECTIVE_FEE_PCT, ROUND_TRIP_FEE_PCT
    global REGIME_VOLATILE_ATR, REGIME_TRENDING_ATR, REGIME_TRENDING_EMA
    global PAIRS
    global DRIFT_PAPER, DRIFT_SUBACCOUNT

    HELIUS_RPC_URL = os.getenv(
        "SOLANA_HELIUS_RPC",
        "https://api.mainnet-beta.solana.com",
    ).strip()

    WALLET_PRIVATE_KEY = os.getenv("SOLANA_WALLET_KEY", "").strip()

    PAPER = _bool("SOLANA_PAPER", True)

    CAPITAL_USDC   = _float("SOLANA_CAPITAL", 200.0)
    TRADE_SIZE_USDC = _float("SOLANA_TRADE_SIZE", 50.0)
    MAX_CONCURRENT  = max(1, _int("SOLANA_MAX_CONCURRENT", 2))
    MAX_HOLD_MINUTES = _int("SOLANA_MAX_HOLD_MINUTES", 15)
    COOLDOWN_SECONDS = _int("SOLANA_COOLDOWN_SECONDS", 90)

    MIN_SCORE      = _int("SOLANA_MIN_SCORE", 6)
    TRAIL_PCT      = _float("SOLANA_TRAIL_PCT",      0.0)
    COMPOUND_PCT   = _float("SOLANA_COMPOUND_PCT",   0.0)   # % of balance per trade; 0 = fixed TRADE_SIZE_USDC
    MIN_TRADE_USDC = _float("SOLANA_MIN_TRADE_USDC", 5.0)   # floor when compound mode is on

    # Jupiter slippage tolerance in basis points (50 bps = 0.5 %)
    SLIPPAGE_BPS = _int("SOLANA_SLIPPAGE_BPS", 50)
    SLIPPAGE_PCT = SLIPPAGE_BPS / 100.0  # as percentage (0.5)

    # Jupiter charges 0.25 % per swap side (maker/taker unified).
    # Slippage is an additional cost estimated at half of SLIPPAGE_BPS.
    MAKER_FEE_PCT     = _float("SOLANA_FEE_PCT", 0.25)
    EFFECTIVE_FEE_PCT  = MAKER_FEE_PCT
    ROUND_TRIP_FEE_PCT = EFFECTIVE_FEE_PCT * 2

    # Regime sensitivity (same meaning as the Coinbase bot).
    REGIME_VOLATILE_ATR  = _float("SOLANA_REGIME_VOLATILE_ATR",  0.8)
    REGIME_TRENDING_ATR  = _float("SOLANA_REGIME_TRENDING_ATR",  0.4)
    REGIME_TRENDING_EMA  = _float("SOLANA_REGIME_TRENDING_EMA",  0.15)

    # Pairs to scan — symbols only; full mint/pool config is in pairs.py
    PAIRS = _list(
        "SOLANA_PAIRS",
        ["JTO", "BONK", "JUP", "PYTH", "WIF"],
    )

    # Drift Protocol perpetuals (SHORT trading)
    # DRIFT_PAPER=true  → paper simulation (default, no driftpy needed)
    # DRIFT_PAPER=false → live Drift execution via driftpy SDK
    DRIFT_PAPER      = _bool("DRIFT_PAPER",      True)
    DRIFT_SUBACCOUNT = _int("DRIFT_SUBACCOUNT",  0)


def validate() -> None:
    """Raise ValueError if live-mode credentials are missing."""
    if PAPER:
        return
    if not WALLET_PRIVATE_KEY or len(WALLET_PRIVATE_KEY) < 40:
        raise ValueError(
            "SOLANA_WALLET_KEY is missing. Paste the base58 private key "
            "from your Solana wallet, or set SOLANA_PAPER=true."
        )
    if "mainnet-beta.solana.com" in HELIUS_RPC_URL:
        import warnings
        warnings.warn(
            "Using public Solana RPC. Set SOLANA_HELIUS_RPC to your Helius URL "
            "for better reliability.",
            stacklevel=2,
        )


reload()
