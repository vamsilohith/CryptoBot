"""Drift Protocol perp market registry.

Data sources:
  kraken_pair set  → Kraken public OHLC API (real price, not Solana-wrapped)
  kraken_pair None → GeckoTerminal Solana pool (native Solana tokens only)

Verify market indices at: https://app.drift.trade/markets
"""

MARKETS: dict[str, dict] = {

    # ── Tier 1 mainstream — Kraken data, tuned TP/SL ─────────────────────────

    "BTC": {
        "market_index": 1,
        "pool_address": "",
        "kraken_pair":  "XBTUSD",
        "binance_sym":  "BTCUSDT",   # primary history source — unlimited 1m depth
        "cg_id":        "bitcoin",
        "tp_pct": 0.7,   "sl_pct": 0.35,  "horizon": 90,  # extended 45→90: more room for BTC's slow moves
    },
    "ETH": {
        "market_index": 2,
        "pool_address": "",
        "kraken_pair":  "ETHUSD",
        "binance_sym":  "ETHUSDT",
        "cg_id":        "ethereum",
        "tp_pct": 0.7,   "sl_pct": 0.35,  "horizon": 45,  # break-even WR 44.8% vs old 60%
    },
    "SOL": {
        "market_index": 0,
        "pool_address": "Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE",
        "kraken_pair":  "SOLUSD",
        "binance_sym":  "SOLUSDT",
        "cg_id":        "solana",
        "tp_pct": 0.6,   "sl_pct": 0.30,  "horizon": 40,  # break-even WR 46.7% vs old 60%
    },
    "XRP": {
        "market_index": 37,
        "pool_address": "",
        "kraken_pair":  "XRPUSD",
        "binance_sym":  "XRPUSDT",
        "cg_id":        "ripple",
        "tp_pct": 0.6,   "sl_pct": 0.30,  "horizon": 40,  # break-even WR 46.7% vs old 60%
    },
    "DOGE": {
        "market_index": 9,
        "pool_address": "",
        "kraken_pair":  "XDGUSD",
        "binance_sym":  "DOGEUSDT",
        "cg_id":        "dogecoin",
        "tp_pct": 0.8,   "sl_pct": 0.40,  "horizon": 45,  # break-even WR 43.3% vs old 53%
    },
    "AVAX": {
        "market_index": 5,
        "pool_address": "",
        "kraken_pair":  "AVAXUSD",
        "cg_id":        "avalanche-2",
        "tp_pct": 0.8,   "sl_pct": 0.4,   "horizon": 25,
    },
    "LINK": {
        "market_index": 10,
        "pool_address": "",
        "kraken_pair":  "LINKUSD",
        "cg_id":        "chainlink",
        "tp_pct": 0.8,   "sl_pct": 0.4,   "horizon": 25,
    },
    "APT": {
        "market_index": 14,
        "pool_address": "",
        "kraken_pair":  "APTUSD",
        "cg_id":        "aptos",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "SUI": {
        "market_index": 16,
        "pool_address": "",
        "kraken_pair":  "SUIUSD",
        "cg_id":        "sui",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "ARB": {
        "market_index": 8,
        "pool_address": "",
        "kraken_pair":  "ARBUSD",
        "cg_id":        "arbitrum",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "OP": {
        "market_index": 13,
        "pool_address": "",
        "kraken_pair":  "OPUSD",
        "cg_id":        "optimism",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "INJ": {
        "market_index": 26,
        "pool_address": "",
        "kraken_pair":  "INJUSD",
        "cg_id":        "injective-protocol",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "LDO": {
        "market_index": 34,
        "pool_address": "",
        "kraken_pair":  "LDOUSD",
        "cg_id":        "lido-dao",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "TIA": {
        "market_index": 33,
        "pool_address": "",
        "kraken_pair":  "TIAUSD",
        "cg_id":        "celestia",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },
    "SEI": {
        "market_index": 24,
        "pool_address": "",
        "kraken_pair":  "SEIUSD",
        "cg_id":        "sei-network",
        "tp_pct": 1.0,   "sl_pct": 0.5,   "horizon": 20,
    },

    # ── Tier 2 — Solana-native (GeckoTerminal pools, Solana bot overlap) ──────
    # These remain available for live discovery but not in TEST_SYMBOLS

    "BONK": {
        "market_index": 4,
        "pool_address": "6oFWm7KPLfxnwMb3z5xwBoXNSPP3JJyirAPqPSiVcnsp",
        "cg_id":        "bonk",
    },
    "JTO": {
        "market_index": 17,
        "pool_address": "Eqv1tJGkLFeH4giGy8vqKxF4NJBHtGR5cGmKG6cpVy4Z",
        "cg_id":        "jito-governance-token",
    },
    "WIF": {
        "market_index": 19,
        "pool_address": "EP2ib6dYdEeqD8MfE2ezHCxX3kP3K2eLKkirfPm5eyMx",
        "cg_id":        "dogwifcoin",
    },
    "JUP": {
        "market_index": 20,
        "pool_address": "C8Gr6AUuq9hEdSYJzoEpNcdjpojPZwqG5MtQbeouNNwg",
        "cg_id":        "jupiter-exchange-solana",
    },
    "RNDR": {
        "market_index": 21,
        "pool_address": "4GYuLRFYNSFpNqP8cKZnkEPeGbkr9DKH3bDi2YUFkgS4",
        "cg_id":        "render-token",
    },
    "W": {
        "market_index": 22,
        "pool_address": "HVDoKvGEBmF7WT5cSKPGm5rT19BqJqkAmqVXcGbF2jzT",
        "cg_id":        "wormhole",
    },
    "TNSR": {
        "market_index": 23,
        "pool_address": "HLmqeL62xR1QoZ1HKKbXotxcfNBSUhnHRMuSqQ5GQ7h6",
        "cg_id":        "tensor",
    },
    "RAY": {
        "market_index": 25,
        "pool_address": "2AXXcN6oN9bBT5owwmTH53C7QHUXvhLeu718Kqt8rvY2",
        "cg_id":        "raydium",
    },
    "DRIFT": {
        "market_index": 28,
        "pool_address": "9kx6CHCKtGqDYMq4KPhpxFCZorgJZDFXT9a5iJx9S1Ab",
        "cg_id":        "drift-protocol",
    },
    "KMNO": {
        "market_index": 30,
        "pool_address": "2nJjE2ba3iGtefN4UNM1KN5FdYCwssU4Bzhc8URceqh6",
        "cg_id":        "kamino",
    },
    "POPCAT": {
        "market_index": 32,
        "pool_address": "FRhB8L7Y9Qq41qZXYLtC2nw8An1RJfLLxRF2x9RwLLMo",
        "cg_id":        "popcat",
    },
    "PYTH": {
        "market_index": 12,
        "pool_address": "9n3dSLrERZQp95dHXywft7xV8D8xnGFLaUHtEhQVaXaC",
        "cg_id":        "pyth-network",
    },
}

# ── Helper lookups ────────────────────────────────────────────────────────────

_CG_TO_SYMBOL: dict[str, str] = {v["cg_id"]: k for k, v in MARKETS.items()}
ALL_SYMBOLS:   set[str]       = set(MARKETS.keys())


def cg_symbol_to_drift(cg_symbol: str) -> str | None:
    upper = cg_symbol.upper()
    if upper in MARKETS:
        return upper
    alias = {"RENDER": "RNDR", "WORMHOLE": "W", "WBTC": "BTC", "WETH": "ETH"}
    return alias.get(upper)


def get_binance_sym(symbol: str) -> str | None:
    return MARKETS.get(symbol, {}).get("binance_sym")

def get_pool_address(symbol: str) -> str:
    return MARKETS.get(symbol, {}).get("pool_address", "")

def get_kraken_pair(symbol: str) -> str | None:
    return MARKETS.get(symbol, {}).get("kraken_pair")

def get_market_index(symbol: str) -> int | None:
    m = MARKETS.get(symbol)
    return m["market_index"] if m else None

def is_listed(symbol: str) -> bool:
    return symbol.upper() in MARKETS

def get_tp_sl(symbol: str, default_tp: float, default_sl: float) -> tuple[float, float]:
    m = MARKETS.get(symbol, {})
    return m.get("tp_pct", default_tp), m.get("sl_pct", default_sl)

def get_horizon(symbol: str, default: int = 20) -> int:
    return MARKETS.get(symbol, {}).get("horizon", default)
