"""Solana token pair definitions and GeckoTerminal pool lookup.

Each PairConfig holds the token mint address and the GeckoTerminal pool
address for the highest-liquidity USDC pool. Pool addresses are resolved
lazily at startup via resolve_pools(); hardcoded fallbacks cover the most
common pools so the bot can still run if GeckoTerminal is temporarily down.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

log = logging.getLogger("solana.pairs")

USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"

# token decimals (for converting raw lamports ↔ UI amounts)
_DECIMALS = {
    "JTO":    9,
    "BONK":   5,
    "JUP":    6,
    "PYTH":   6,
    "WIF":    6,
    "RNDR":   8,
    "USDC":   6,
    "DRIFT":  6,
    "KMNO":   6,
    "POPCAT": 9,
    "RAY":    6,
    "WBTC":   8,
}

# Known mint addresses. These are stable (never change for a given token).
MINT_ADDRESS = {
    "JTO":    "jtojtomepa8beP8AuQc6eXt5FriJwfFMwjx2ZEqjjRh",
    "BONK":   "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
    "JUP":    "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN",
    "PYTH":   "HZ1JovNiVvGrGNiiYvEozEVgZ58xaU3RKwX8eACQBCt3",
    "WIF":    "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm",
    "RNDR":   "rndrizKT3MK1iimdxRdWabcF7Zg7AR5T4nud4EkHBof",
    "DRIFT":  "DriFtupJYLTosbwoN8koMbEYSx54aFAVLddWsbksjwg7",
    "KMNO":   "KMNo3nJsBXfcpJTVhZcXLW7RmTwTt4GVFE7suUBo9sS",
    "POPCAT": "7GCihgDB8fe6KNjn2MYtkzZcRjQy3t9GHdC8uHYmW2hr",
    "RAY":    "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R",
    "WBTC":   "3NZ9JMVBmGAqocybic2c7LQCJScmgsAZ6vQqTDzcqmJh",
}

# Hardcoded fallback pool addresses (main USDC pool on Raydium/Orca for each).
# Updated by resolve_pools() at runtime with whatever GeckoTerminal reports as
# the highest-liquidity pool, so these only matter if the API call fails.
_FALLBACK_POOL = {
    "JTO":    "Eqv1tJGkLFeH4giGy8vqKxF4NJBHtGR5cGmKG6cpVy4Z",
    "BONK":   "6oFWm7KPLfxnwMb3z5xwBoXNSPP3JJyirAPqPSiVcnsp",  # updated 2026-06-19 ($611k/day)
    "JUP":    "C8Gr6AUuq9hEdSYJzoEpNcdjpojPZwqG5MtQbeouNNwg",   # updated 2026-06-19 ($1.2M/day)
    "PYTH":   "9n3dSLrERZQp95dHXywft7xV8D8xnGFLaUHtEhQVaXaC",  # PYTH/SOL 0.25% — updated 2026-06-19
    "WIF":    "EP2ib6dYdEeqD8MfE2ezHCxX3kP3K2eLKkirfPm5eyMx",
    "RNDR":   "4GYuLRFYNSFpNqP8cKZnkEPeGbkr9DKH3bDi2YUFkgS4",
    "DRIFT":  "9kx6CHCKtGqDYMq4KPhpxFCZorgJZDFXT9a5iJx9S1Ab",
    "KMNO":   "2nJjE2ba3iGtefN4UNM1KN5FdYCwssU4Bzhc8URceqh6",
    "POPCAT": "FRhB8L7Y9Qq41qZXYLtC2nw8An1RJfLLxRF2x9RwLLMo",
    "RAY":    "2AXXcN6oN9bBT5owwmTH53C7QHUXvhLeu718Kqt8rvY2",
    "WBTC":   "8Re9ESfUWCTKKZ5iKQW4WB2DLsDjPyT2ifzQUopQ5BAs",
}


@dataclass
class PairConfig:
    symbol: str
    mint: str
    decimals: int
    pool_address: str = field(default="")

    @property
    def display(self):
        return f"{self.symbol}/USDC"


def _fetch_best_pool(mint: str, retries: int = 2) -> Optional[str]:
    """Ask GeckoTerminal for the highest-liquidity USDC pool for this mint."""
    url = f"https://api.geckoterminal.com/api/v2/networks/solana/tokens/{mint}/pools"
    headers = {"Accept": "application/json"}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, params={"page": 1}, timeout=10)
            resp.raise_for_status()
            pools = resp.json().get("data", [])
            for pool in pools:
                attrs = pool.get("attributes", {})
                name = attrs.get("name", "")
                # Pick first pool that mentions USDC (highest liquidity = first result)
                if "USDC" in name.upper():
                    return pool["attributes"].get("address") or pool.get("id", "").split("_")[-1]
            if pools:
                addr = pools[0]["attributes"].get("address") or pools[0].get("id", "").split("_")[-1]
                return addr
        except Exception as exc:
            log.warning("Pool lookup failed (attempt %d): %s", attempt + 1, exc)
            if attempt < retries - 1:
                time.sleep(1)
    return None


def resolve_pools(symbols: list[str]) -> list[PairConfig]:
    """Build PairConfig list, resolving live pool addresses from GeckoTerminal.

    Falls back to hardcoded pool addresses if the API call fails.
    Skips any symbol not in MINT_ADDRESS.
    """
    pairs = []
    for sym in symbols:
        mint = MINT_ADDRESS.get(sym)
        if not mint:
            log.warning("Unknown symbol %s — skipping", sym)
            continue

        pool = _fetch_best_pool(mint) or _FALLBACK_POOL.get(sym, "")
        if not pool:
            log.warning("No pool found for %s — skipping", sym)
            continue

        pairs.append(PairConfig(
            symbol=sym,
            mint=mint,
            decimals=_DECIMALS.get(sym, 9),
            pool_address=pool,
        ))
        log.info("Resolved %s/USDC pool: %s", sym, pool)

    return pairs


def make_pairs(symbols: list[str]) -> list[PairConfig]:
    """Shortcut: build PairConfig list using hardcoded fallback pools only (no API call)."""
    pairs = []
    for sym in symbols:
        mint = MINT_ADDRESS.get(sym)
        if not mint:
            continue
        pairs.append(PairConfig(
            symbol=sym,
            mint=mint,
            decimals=_DECIMALS.get(sym, 9),
            pool_address=_FALLBACK_POOL.get(sym, ""),
        ))
    return pairs
