"""Top crypto mover discovery — finds the best trending coins every 3 hours.

Uses CoinGecko free API (no key required, works globally from US).
Discovered symbols are filtered against the Drift Protocol perp market registry
in drift_markets.py — only coins with a listed Drift perp are tradeable.

Scoring: abs(price_change_24h_pct) * log10(total_volume_usd)
  → rewards assets that are BOTH moving fast AND heavily traded.

Standalone usage:
    python discovery.py          # prints top 5 movers right now
    python discovery.py --n 10   # top 10
"""
import math
import sys
import logging
import requests

import config
from drift_markets import cg_symbol_to_drift, is_listed

log = logging.getLogger("drift.discovery")

COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"

STABLECOINS = {
    "usdt", "usdc", "busd", "dai", "tusd", "frax", "usdp",
    "gusd", "ustc", "eur", "fdusd", "pyusd", "usde", "susd",
    "usds", "usd0", "crvusd", "sfrax",
}


def _fetch_coingecko(page: int = 1, per_page: int = 250) -> list[dict]:
    try:
        resp = requests.get(COINGECKO_MARKETS_URL, params={
            "vs_currency":            "usd",
            "order":                  "volume_desc",
            "per_page":               per_page,
            "page":                   page,
            "price_change_percentage":"24h",
            "sparkline":              "false",
        }, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        log.error("CoinGecko fetch failed: %s", exc)
        return []


def top_movers(n: int | None = None,
               min_volume: float | None = None,
               min_change: float | None = None) -> list[str]:
    """Return up to `n` Drift perp symbols sorted by trending score.

    Returns plain symbols like ["SOL", "WIF", "JTO"] — no USDT suffix.
    Only returns symbols listed on Drift Protocol.
    """
    n          = n          or config.MAX_SYMBOLS
    min_volume = min_volume or config.MIN_VOLUME_USD
    min_change = min_change or config.MIN_CHANGE_PCT

    coins      = _fetch_coingecko()
    candidates = []

    for c in coins:
        cg_sym = c.get("symbol", "").lower()
        if cg_sym in STABLECOINS:
            continue
        try:
            vol    = float(c.get("total_volume", 0))
            change = abs(float(c.get("price_change_percentage_24h") or 0))
            price  = float(c.get("current_price", 0))
        except (TypeError, ValueError):
            continue

        if vol < min_volume or change < min_change or price <= 0:
            continue

        drift_sym = cg_symbol_to_drift(cg_sym)
        if drift_sym is None:
            continue

        score = change * math.log10(max(vol, 1))
        candidates.append((drift_sym, score, change, vol))

    candidates.sort(key=lambda x: x[1], reverse=True)
    seen, result = set(), []
    for sym, *_ in candidates:
        if sym not in seen:
            seen.add(sym)
            result.append(sym)
        if len(result) >= n:
            break

    log.info("Discovery: %d Drift-listed movers → top %d: %s", len(candidates), n, result)
    return result


def describe_movers(n: int = 10) -> list[dict]:
    """Return rich dicts for display."""
    coins      = _fetch_coingecko()
    candidates = []

    for c in coins:
        cg_sym = c.get("symbol", "").lower()
        if cg_sym in STABLECOINS:
            continue
        try:
            vol    = float(c.get("total_volume", 0))
            change = float(c.get("price_change_percentage_24h") or 0)
            price  = float(c.get("current_price", 0))
        except (TypeError, ValueError):
            continue

        if vol < config.MIN_VOLUME_USD or abs(change) < config.MIN_CHANGE_PCT or price <= 0:
            continue

        drift_sym = cg_symbol_to_drift(cg_sym)
        if drift_sym is None:
            continue

        score = abs(change) * math.log10(max(vol, 1))
        candidates.append({
            "symbol": drift_sym,
            "price":  price,
            "change": round(change, 2),
            "volume": round(vol / 1e6, 1),
            "score":  round(score, 2),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    seen, result = set(), []
    for row in candidates:
        if row["symbol"] not in seen:
            seen.add(row["symbol"])
            result.append(row)
        if len(result) >= n:
            break
    return result


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config.MAX_SYMBOLS)
    args = parser.parse_args()

    print(f"\n{'Symbol':<10} {'Price':>12} {'Change%':>9} {'Vol $M':>10} {'Score':>8}  Drift")
    print("-" * 60)
    for row in describe_movers(args.n):
        arrow = "+" if row["change"] >= 0 else "-"
        print(f"{row['symbol']:<10} {row['price']:>12.6f} "
              f"{arrow}{abs(row['change']):>7.2f}% {row['volume']:>9.1f}M "
              f"{row['score']:>8.2f}  listed")
    print()
