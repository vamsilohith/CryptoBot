"""Download 1-minute OHLCV history from GeckoTerminal into data/<SYMBOL>_1m.csv.

Usage:
    python fetch_history.py              # fetch all pairs in config, last 30 days
    python fetch_history.py JTO --days 7
    python fetch_history.py --all --days 14

GeckoTerminal free tier returns up to 1 000 candles per request. At 1-minute
resolution that is ~16.7 hours, so we page backward using the `before_timestamp`
parameter until we have the requested number of days, then write oldest-first.
"""

import argparse
import csv
import os
import sys
import time

import requests

# Allow running from the solana_bot/ directory directly
sys.path.insert(0, os.path.dirname(__file__))

import config
from pairs import make_pairs, MINT_ADDRESS

GECKO_OHLCV_URL = (
    "https://api.geckoterminal.com/api/v2/networks/solana/pools/{pool}/ohlcv/minute"
)
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
PAGE_SIZE  = 1000   # GeckoTerminal max candles per request
PAUSE_SEC  = 1.5    # polite delay between pages (free tier ~60 req/min)


def _fetch_page(pool_address: str, before_ts: int | None = None) -> list:
    """Fetch one page of candles (up to PAGE_SIZE). Returns oldest-first list."""
    params = {"aggregate": 1, "limit": PAGE_SIZE, "currency": "usd"}
    if before_ts:
        params["before_timestamp"] = before_ts
    url = GECKO_OHLCV_URL.format(pool=pool_address)
    for attempt in range(5):
        resp = requests.get(url, headers={"Accept": "application/json"}, params=params, timeout=15)
        if resp.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f" [rate-limited, waiting {wait}s]", end="", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        candles = resp.json()["data"]["attributes"].get("ohlcv_list", [])
        return candles
    raise RuntimeError(f"Rate-limited after 5 retries for pool {pool_address}")


def fetch_symbol(symbol: str, pool_address: str, days: int) -> list:
    """Download `days` days of 1-minute candles for one symbol. Returns list of rows."""
    target_minutes = days * 24 * 60
    all_candles: list = []
    before_ts = None

    print(f"  Fetching {symbol} ({days}d = {target_minutes} bars) …", end="", flush=True)
    while len(all_candles) < target_minutes:
        page = _fetch_page(pool_address, before_ts)
        if not page:
            break

        # Prepend (page is older than what we already have)
        all_candles = page + all_candles
        oldest_ts   = int(page[0][0])
        before_ts   = oldest_ts

        print(".", end="", flush=True)
        time.sleep(PAUSE_SEC)

    print(f" {len(all_candles)} bars")
    return all_candles


def save_csv(symbol: str, candles: list):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{symbol}_1m.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for row in candles:
            writer.writerow(row)
    print(f"  Saved -> {path}")


def main():
    parser = argparse.ArgumentParser(description="Download GeckoTerminal OHLCV history")
    parser.add_argument("symbols", nargs="*", help="Token symbols (e.g. JTO BONK)")
    parser.add_argument("--all",  action="store_true", help="Fetch all configured pairs")
    parser.add_argument("--days", type=int, default=30, help="Days of history (default 30)")
    args = parser.parse_args()

    if args.all:
        symbols = config.PAIRS
    elif args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        symbols = config.PAIRS

    pairs = make_pairs(symbols)
    if not pairs:
        print("No valid pairs found. Check SOLANA_PAIRS in .env or pass symbols as arguments.")
        sys.exit(1)

    print(f"Downloading {args.days}d of 1-min candles for: {[p.symbol for p in pairs]}")
    for pair in pairs:
        if not pair.pool_address:
            print(f"  {pair.symbol}: no pool address configured — skipping")
            continue
        candles = fetch_symbol(pair.symbol, pair.pool_address, args.days)
        if candles:
            save_csv(pair.symbol, candles)


if __name__ == "__main__":
    main()
