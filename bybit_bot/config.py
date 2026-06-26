"""Configuration — loads from .env in the bybit_bot directory."""
import os
from pathlib import Path

_root = Path(__file__).parent
_env  = _root / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).lower() in ("true", "1", "yes")

def _int(key: str, default: int) -> int:
    try: return int(os.getenv(key, str(default)))
    except ValueError: return default

def _float(key: str, default: float) -> float:
    try: return float(os.getenv(key, str(default)))
    except ValueError: return default


# ── Solana / Drift credentials ────────────────────────────────────────────────
HELIUS_RPC_URL    = os.getenv("HELIUS_RPC_URL", "")
WALLET_PRIVATE_KEY = os.getenv("WALLET_PRIVATE_KEY", "")
DRIFT_PAPER       = _bool("DRIFT_PAPER", True)   # True = simulate locally, False = live Drift

# ── Capital ───────────────────────────────────────────────────────────────────
CAPITAL_USDC     = _float("CAPITAL_USDC",  224.0)
TRADE_PCT        = _float("TRADE_PCT",     0.20)   # fraction of balance per trade
MIN_TRADE_USDC   = _float("MIN_TRADE_USDC", 5.0)

# ── Position management ───────────────────────────────────────────────────────
MAX_CONCURRENT   = _int("MAX_CONCURRENT",    5)
MAX_HOLD_MINUTES = _int("MAX_HOLD_MINUTES",  15)
COOLDOWN_SECONDS = _int("COOLDOWN_SECONDS",  90)
TP_PCT           = _float("TP_PCT",          1.0)
SL_PCT           = _float("SL_PCT",          0.5)
TRAIL_PCT        = _float("TRAIL_PCT",       0.0)   # 0 = disabled
ML_THRESHOLD     = _float("ML_THRESHOLD",    0.55)

# ── Discovery ─────────────────────────────────────────────────────────────────
# When set, bypasses live discovery and uses this fixed list (e.g. "BTC,ETH,SOL")
_ts = os.getenv("TEST_SYMBOLS", "").strip()
TEST_SYMBOLS: list[str] = [s.strip().upper() for s in _ts.split(",") if s.strip()] if _ts else []

DISCOVERY_INTERVAL_HOURS = _float("DISCOVERY_INTERVAL_HOURS", 3.0)
MIN_VOLUME_USD           = _float("MIN_VOLUME_USD",   10_000_000)
MIN_CHANGE_PCT           = _float("MIN_CHANGE_PCT",   3.0)
MAX_SYMBOLS              = _int("MAX_SYMBOLS",         5)

# ── History download ──────────────────────────────────────────────────────────
HISTORY_DAYS = _int("HISTORY_DAYS", 30)   # days of 1m candles to download

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_PORT = _int("DASHBOARD_PORT", 8080)
