"""Download historical 1-minute candles from Coinbase's PUBLIC market endpoint
into a local CSV cache (data/<PAIR>_1m.csv) for the backtester. No API keys.

Usage:
    python fetch_history.py BTC-USD --days 60
    python fetch_history.py --all --days 30      # every pair in config.PAIRS
"""

import argparse
import csv
import os
import time

import requests

import config

# Always use the LIVE public endpoint for history (sandbox has no real history).
BASE = config.LIVE_REST_URL
GRANULARITY = "ONE_MINUTE"
MAX_CANDLES = 300          # Coinbase caps a candles request at ~300 buckets
CHUNK_SECONDS = MAX_CANDLES * 60
REQUEST_PAUSE = 0.20       # be polite to the public endpoint
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIELDS = ["start", "open", "high", "low", "close", "volume"]


def _fetch_chunk(pair, start, end):
    url = f"{BASE}/api/v3/brokerage/market/products/{pair}/candles"
    params = {"start": str(start), "end": str(end), "granularity": GRANULARITY}
    for attempt in (1, 2, 3):
        try:
            r = requests.get(url, params=params, timeout=15)
            r.raise_for_status()
            return r.json().get("candles", [])
        except requests.RequestException as exc:
            if attempt == 3:
                print(f"  ! {pair} {start}-{end} failed: {exc}")
                return []
            time.sleep(0.5 * attempt)
    return []


def fetch_pair(pair, days):
    end = int(time.time())
    earliest = end - days * 86400
    rows = {}  # start -> candle (dedupe by timestamp)
    cursor = end
    while cursor > earliest:
        chunk_start = max(earliest, cursor - CHUNK_SECONDS)
        candles = _fetch_chunk(pair, chunk_start, cursor)
        if not candles:
            cursor = chunk_start  # skip the gap and keep going
            continue
        for c in candles:
            rows[int(c["start"])] = c
        cursor = chunk_start
        time.sleep(REQUEST_PAUSE)
        print(f"\r  {pair}: {len(rows)} candles…", end="", flush=True)

    if not rows:
        print(f"\r  {pair}: no data")
        return 0

    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{pair}_1m.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        for ts in sorted(rows):
            c = rows[ts]
            writer.writerow([ts, c["open"], c["high"], c["low"],
                             c["close"], c.get("volume", 0)])
    print(f"\r  {pair}: {len(rows)} candles -> {path}")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Fetch Coinbase 1m candle history")
    parser.add_argument("pair", nargs="?", help="e.g. BTC-USD")
    parser.add_argument("--all", action="store_true", help="fetch all config.PAIRS")
    parser.add_argument("--days", type=int, default=30, help="history length in days")
    args = parser.parse_args()

    if args.all:
        pairs = config.PAIRS
    elif args.pair:
        pairs = [args.pair.upper()]
    else:
        parser.error("give a PAIR or --all")

    print(f"Fetching {args.days}d of 1m candles from {BASE} for {len(pairs)} pair(s)")
    total = 0
    for pair in pairs:
        total += fetch_pair(pair, args.days)
    print(f"Done. {total} candles cached in {DATA_DIR}")


if __name__ == "__main__":
    main()
