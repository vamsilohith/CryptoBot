"""Download 1-minute OHLCV history.

Sources:
  - GeckoTerminal Solana pools  → native Solana tokens (SOL, WIF, JUP, BONK …)
  - Kraken public OHLC API      → BTC, ETH (real prices, not wrapped Solana tokens)

Saves to bybit_bot/data/candles/{SYMBOL}_1m.csv

Standalone usage:
    python history.py SOL
    python history.py BTC ETH SOL WIF JUP
"""
import csv
import logging
import os
import sys
import time

import requests

import config
from drift_markets import get_pool_address, get_kraken_pair, get_binance_sym

log = logging.getLogger("drift.history")

GECKO_URL      = "https://api.geckoterminal.com/api/v2/networks/solana/pools/{pool}/ohlcv/minute"
KRAKEN_URL     = "https://api.kraken.com/0/public/OHLC"
BINANCE_URL    = "https://api.binance.com/api/v3/klines"
OKX_HIST_URL   = "https://www.okx.com/api/v5/market/history-candles"
CANDLES_DIR  = os.path.join(os.path.dirname(__file__), "data", "candles")
PAGE_SIZE    = 1000
GECKO_PAUSE  = 4.0   # seconds between GeckoTerminal pages
KRAKEN_PAUSE = 1.5
BINANCE_PAUSE = 0.3  # Binance public API: 1200 req/min weight limit — very generous


# ── Binance fetcher (primary for mainstream coins) ───────────────────────────

def _fetch_binance(symbol: str, binance_sym: str, target: int) -> list:
    """Fetch up to `target` 1m bars from Binance public API.

    Binance /api/v3/klines returns up to 1000 bars per page, paginated by
    startTime. No API key required. Stores years of 1m data (unlike Kraken's
    720-bar limit). Returns rows oldest-first as [ts, open, high, low, close, vol].
    """
    import math
    start_ms  = int((time.time() - target * 60) * 1000)
    all_rows  = []
    seen_ts   = set()
    n_pages   = math.ceil(target / 1000) + 2
    log.info("%s: fetching from Binance (%s, ~%d pages)...", symbol, binance_sym, n_pages)

    for _ in range(n_pages):
        for attempt in range(4):
            try:
                resp = requests.get(
                    BINANCE_URL,
                    params={"symbol": binance_sym, "interval": "1m",
                            "limit": 1000, "startTime": start_ms},
                    timeout=20,
                )
                if resp.status_code == 451:
                    log.warning("%s: Binance geo-blocked (451) — skipping", symbol)
                    return []
                if resp.status_code == 429:
                    log.warning("Binance rate limit — waiting 30s")
                    time.sleep(30)
                    continue
                resp.raise_for_status()
                rows_raw = resp.json()
                break
            except Exception as exc:
                log.warning("Binance fetch attempt %d failed: %s", attempt + 1, exc)
                time.sleep(5)
                rows_raw = []
        else:
            break

        if not rows_raw:
            break

        # Binance kline: [openTime, open, high, low, close, volume, closeTime, ...]
        new_rows = []
        for r in rows_raw:
            ts = int(r[0]) // 1000   # ms → seconds
            if ts not in seen_ts:
                seen_ts.add(ts)
                new_rows.append([ts, float(r[1]), float(r[2]),
                                  float(r[3]), float(r[4]), float(r[5])])
        if not new_rows:
            break

        all_rows.extend(new_rows)
        log.debug("%s: %d bars so far", symbol, len(all_rows))
        # Next page starts 1ms after the last bar's close time
        start_ms = int(rows_raw[-1][6]) + 1
        if len(all_rows) >= target:
            break
        time.sleep(BINANCE_PAUSE)

    all_rows.sort(key=lambda r: r[0])
    log.info("%s: Binance returned %d bars (%.1f days)", symbol, len(all_rows),
             len(all_rows) / 1440)
    return all_rows


# ── OKX fetcher (fallback — free, US-accessible, no auth, 100 bars/page) ──────

# Symbol map: Drift symbol → OKX instId
_OKX_INST = {"BTC": "BTC-USDT", "ETH": "ETH-USDT", "SOL": "SOL-USDT",
              "XRP": "XRP-USDT", "DOGE": "DOGE-USDT", "AVAX": "AVAX-USDT",
              "LINK": "LINK-USDT", "APT": "APT-USDT", "SUI": "SUI-USDT",
              "ARB": "ARB-USDT", "OP": "OP-USDT", "INJ": "INJ-USDT"}
OKX_PAUSE = 0.25   # 40 req/2s public limit → safe at 4 req/s


def _fetch_okx(symbol: str, target: int) -> list:
    """Fetch up to `target` 1m bars from OKX history-candles (free, no geo-block).

    OKX returns 100 bars/page newest-first. Paginates backwards using `after`
    (= ms timestamp; returns bars with ts OLDER than this value).
    Returns rows oldest-first: [ts_seconds, open, high, low, close, volume].
    """
    inst_id = _OKX_INST.get(symbol)
    if not inst_id:
        return []

    import math
    all_rows = []
    seen_ts  = set()
    after_ms = str(int(time.time() * 1000))   # start from now, page backwards
    n_pages  = math.ceil(target / 100) + 2
    log.info("%s: fetching from OKX (%s, ~%d pages)...", symbol, inst_id, n_pages)

    for _ in range(n_pages):
        for attempt in range(4):
            try:
                resp = requests.get(
                    OKX_HIST_URL,
                    params={"instId": inst_id, "bar": "1m", "limit": 100, "after": after_ms},
                    timeout=20,
                )
                resp.raise_for_status()
                data = resp.json()
                if data.get("code") != "0":
                    log.warning("%s: OKX error: %s", symbol, data.get("msg"))
                    rows_raw = []
                else:
                    rows_raw = data.get("data", [])
                break
            except Exception as exc:
                log.warning("OKX attempt %d failed: %s", attempt + 1, exc)
                time.sleep(5)
                rows_raw = []
        else:
            break

        if not rows_raw:
            break

        # OKX format: [ts_ms, open, high, low, close, vol, volCcy, volCcyQuote, confirm]
        new_rows = []
        for r in rows_raw:
            ts = int(r[0]) // 1000
            if ts not in seen_ts and float(r[4]) > 0:
                seen_ts.add(ts)
                new_rows.append([ts, float(r[1]), float(r[2]),
                                  float(r[3]), float(r[4]), float(r[5])])
        if not new_rows:
            break

        # OKX returns newest-first; prepend page (older bars go to front)
        all_rows = new_rows + all_rows
        log.debug("%s: %d bars so far (oldest: %s)", symbol, len(all_rows),
                  time.strftime("%Y-%m-%d %H:%M", time.localtime(all_rows[0][0])))
        # Next page: bars older than the oldest bar we just received
        after_ms = rows_raw[-1][0]   # oldest bar's ts_ms (rows_raw is newest-first)
        if len(all_rows) >= target:
            break
        time.sleep(OKX_PAUSE)

    all_rows.sort(key=lambda r: r[0])
    log.info("%s: OKX returned %d bars (%.1f days)", symbol, len(all_rows),
             len(all_rows) / 1440)
    return all_rows


# ── GeckoTerminal fetcher ─────────────────────────────────────────────────────

def _gecko_page(pool: str, before_ts: int | None = None) -> list:
    params = {"aggregate": 1, "limit": PAGE_SIZE, "currency": "usd"}
    if before_ts:
        params["before_timestamp"] = before_ts
    for attempt in range(5):
        try:
            resp = requests.get(
                GECKO_URL.format(pool=pool),
                headers={"Accept": "application/json"},
                params=params, timeout=20,
            )
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                log.warning("Rate limited — waiting %ds", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["data"]["attributes"].get("ohlcv_list", [])
        except Exception as exc:
            log.warning("GeckoTerminal fetch attempt %d failed: %s", attempt + 1, exc)
            time.sleep(5)
    return []


def _fetch_gecko(symbol: str, pool: str, target: int) -> list:
    """Fetch up to `target` 1m bars from GeckoTerminal. Returns list of rows."""
    candles = []
    before  = None
    log.info("%s: fetching from GeckoTerminal (pool %s)...", symbol, pool[:8])
    while len(candles) < target:
        page = _gecko_page(pool, before)
        if not page:
            break
        candles = page + candles
        before  = int(page[0][0])
        time.sleep(GECKO_PAUSE)
    return candles   # each row: [timestamp, open, high, low, close, volume]


# ── Kraken fetcher ────────────────────────────────────────────────────────────

def _kraken_page(pair: str, since: int | None = None) -> list:
    """Fetch one page (up to 720 bars) from Kraken. Returns rows oldest-first."""
    params = {"pair": pair, "interval": 1}
    if since is not None:
        params["since"] = since
    for attempt in range(5):
        try:
            resp = requests.get(KRAKEN_URL, params=params, timeout=20)
            resp.raise_for_status()
            data   = resp.json()
            errors = data.get("error", [])
            if errors:
                log.warning("Kraken error: %s", errors)
                time.sleep(5)
                continue
            result   = data.get("result", {})
            rows_raw = next((v for k, v in result.items() if k != "last"), [])
            # Kraken row: [time, open, high, low, close, vwap, volume, count]
            return [
                [int(r[0]), float(r[1]), float(r[2]),
                 float(r[3]), float(r[4]), float(r[6])]
                for r in rows_raw
            ]
        except Exception as exc:
            log.warning("Kraken fetch attempt %d failed: %s", attempt + 1, exc)
            time.sleep(5)
    return []


def _fetch_kraken(symbol: str, pair: str, target: int) -> list:
    """Fetch up to `target` 1m bars from Kraken. Returns rows oldest-first.

    Paginates by using the last bar's timestamp + 60s as the next `since`.
    Kraken's `last` field is NOT suitable for pagination — it points to
    the current time, not the next page start.
    """
    import math
    # Start from `target` minutes ago
    since    = int(time.time()) - target * 60
    all_rows = []
    seen_ts  = set()
    log.info("%s: fetching from Kraken (pair %s, ~%d pages)...",
             symbol, pair, math.ceil(target / 720))

    for _ in range(math.ceil(target / 720) + 2):
        rows = _kraken_page(pair, since=since)
        if not rows:
            break
        new_rows = [r for r in rows if r[0] not in seen_ts]
        if not new_rows:
            break
        for r in new_rows:
            seen_ts.add(r[0])
        all_rows.extend(new_rows)
        log.debug("%s: %d bars so far", symbol, len(all_rows))
        # Next page starts one minute after the last bar we received
        since = new_rows[-1][0] + 60
        if len(all_rows) >= target:
            break
        time.sleep(KRAKEN_PAUSE)

    all_rows.sort(key=lambda r: r[0])
    return all_rows   # each row: [timestamp, open, high, low, close, volume]


# ── unified public API ────────────────────────────────────────────────────────

def fetch(symbol: str, days: int | None = None, force: bool = False) -> str:
    """Download history for `symbol`. Returns CSV path, or '' on failure.

    Source priority:
      1. Binance  — used when binance_sym is configured; stores years of 1m data
      2. Kraken   — fallback; limited to last ~720 bars (12h) for 1m interval
      3. GeckoTerminal — Solana-native tokens only
    """
    days = days or config.HISTORY_DAYS
    os.makedirs(CANDLES_DIR, exist_ok=True)
    path = os.path.join(CANDLES_DIR, f"{symbol}_1m.csv")

    target     = days * 1440
    min_cached = int(target * 0.9)   # 90% of requested bars = cache is good enough

    if os.path.exists(path) and not force:
        with open(path) as f:
            count = sum(1 for _ in f) - 1
        if count >= min_cached:
            log.info("%s: cached %d bars (%.1f days), skipping download",
                     symbol, count, count / 1440)
            return path
        log.info("%s: cached %d bars < %d required — re-downloading", symbol, count, min_cached)

    binance_sym = get_binance_sym(symbol)
    kraken_pair = get_kraken_pair(symbol)
    candles     = []

    # Source priority: Binance (deep) → CryptoCompare (deep, global) → Kraken (~12h) → GeckoTerminal
    if binance_sym:
        candles = _fetch_binance(symbol, binance_sym, target)

    if not candles and symbol in _OKX_INST:
        if binance_sym:
            log.info("%s: Binance unavailable — trying OKX", symbol)
        candles = _fetch_okx(symbol, target)

    if not candles and kraken_pair:
        log.info("%s: falling back to Kraken (~12h only)", symbol)
        candles = _fetch_kraken(symbol, kraken_pair, target)

    if not candles:
        pool = get_pool_address(symbol)
        if not pool:
            log.error("%s: all history sources failed", symbol)
            return ""
        candles = _fetch_gecko(symbol, pool, target)

    if not candles:
        log.error("%s: no candles returned", symbol)
        return ""

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for row in candles:
            writer.writerow(row)

    log.info("%s: saved %d bars", symbol, len(candles))
    return path


def load(symbol: str) -> list[dict]:
    """Load saved CSV into list of OHLCV dicts for ml_scorer."""
    path = os.path.join(CANDLES_DIR, f"{symbol}_1m.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "open":   float(row["open"]),
                "high":   float(row["high"]),
                "low":    float(row["low"]),
                "close":  float(row["close"]),
                "volume": float(row.get("volume", 0)),
            })
    return rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    symbols = [s.upper() for s in sys.argv[1:]] or ["SOL"]
    for sym in symbols:
        path = fetch(sym, force=True)
        if path:
            c = load(sym)
            src = "Kraken" if get_kraken_pair(sym) else "GeckoTerminal"
            print(f"  {sym}: {len(c)} bars ({len(c)/1440:.1f} days) [{src}]")
        else:
            print(f"  {sym}: FAILED")
