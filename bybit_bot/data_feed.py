"""GeckoTerminal / Kraken polling price feed for the Drift bot.

Two independent threads:
  1. Tick loop  — polls Kraken Ticker REST every 1s per symbol, updates live price.
  2. Bar loop   — polls Kraken OHLC every 30s, detects new closed bars, triggers ML.

Rate: 5 symbols × 1 req/s tick + 5 req/30s bar = ~10 req/s total.
Kraken public API: 15 req/s hard limit with no key — well within limits.
"""
import logging
import os
import threading
import time
from collections import deque

import requests

import config
from drift_markets import get_pool_address, get_kraken_pair

log = logging.getLogger("drift.feed")

GECKO_URL  = "https://api.geckoterminal.com/api/v2/networks/solana/pools/{pool}/ohlcv/minute"
KRAKEN_TICKER_URL = "https://api.kraken.com/0/public/Ticker"
BUFFER_LEN = 300
POLL_SEC   = 30   # bar detection — check every 30s for new closed bars
TICK_SEC   = 1    # price tick — update live price every 1 second


class DriftFeed:
    """Live 1-minute candle feed backed by GeckoTerminal polling."""

    def __init__(self):
        self._lock      = threading.Lock()
        self._buffers:  dict[str, deque]  = {}   # symbol → deque of candle dicts
        self._ready:    dict[str, bool]   = {}   # symbol → new bar available
        self._prices:   dict[str, float]  = {}   # symbol → latest live price (1s updates)
        self._last_ts:  dict[str, int]    = {}   # symbol → timestamp of last seen bar
        self._symbols:  set[str]          = set()
        self._running   = False
        self._bar_thread:  threading.Thread | None = None
        self._tick_thread: threading.Thread | None = None

    def subscribe(self, symbol: str, initial_candles: list[dict] | None = None):
        """Add symbol to live feed. Pre-load initial_candles into buffer."""
        with self._lock:
            if symbol in self._symbols:
                return
            buf = deque(maxlen=BUFFER_LEN)
            if initial_candles:
                buf.extend(initial_candles[-BUFFER_LEN:])
                if initial_candles:
                    self._prices[symbol]  = initial_candles[-1]["close"]
                    self._last_ts[symbol] = 0   # will update on first poll
            self._buffers[symbol] = buf
            self._ready[symbol]   = False
            self._symbols.add(symbol)
            log.info("Feed: subscribed %s (%d bars pre-loaded)", symbol, len(buf))

    def unsubscribe(self, symbol: str):
        with self._lock:
            self._symbols.discard(symbol)
            self._buffers.pop(symbol, None)
            self._ready.pop(symbol, None)
            self._prices.pop(symbol, None)
            self._last_ts.pop(symbol, None)
            log.info("Feed: unsubscribed %s", symbol)

    def start(self):
        self._running = True
        self._bar_thread = threading.Thread(target=self._bar_loop,
                                            daemon=True, name="drift-bars")
        self._tick_thread = threading.Thread(target=self._tick_loop,
                                             daemon=True, name="drift-ticks")
        self._bar_thread.start()
        self._tick_thread.start()
        log.info("Feed: bar loop (30s) + tick loop (1s) started")

    def stop(self):
        self._running = False

    def last_price(self, symbol: str) -> float:
        with self._lock:
            return self._prices.get(symbol, 0.0)

    def pop_ready(self) -> dict[str, list[dict]]:
        """Return {symbol: candles} for every symbol with a new confirmed bar."""
        result = {}
        with self._lock:
            for sym in list(self._symbols):
                if self._ready.get(sym):
                    self._ready[sym] = False
                    buf = self._buffers.get(sym)
                    if buf:
                        result[sym] = list(buf)
        return result

    def active_symbols(self) -> list[str]:
        with self._lock:
            return list(self._symbols)

    def get_candles(self, symbol: str) -> list[dict]:
        with self._lock:
            buf = self._buffers.get(symbol)
            return list(buf) if buf else []

    # ── bar detection loop (30s) ──────────────────────────────────────────────

    def _bar_loop(self):
        while self._running:
            with self._lock:
                symbols = list(self._symbols)

            for sym in symbols:
                if not self._running:
                    break
                try:
                    self._poll_symbol(sym)
                except Exception as exc:
                    log.error("Feed bar-poll error for %s: %s", sym, exc)
                time.sleep(0.5)   # stagger requests

            time.sleep(max(1, POLL_SEC - len(symbols) // 2))

    # ── 1-second price tick loop ──────────────────────────────────────────────

    def _tick_loop(self):
        """Poll Kraken Ticker every 1s for live price updates per symbol."""
        while self._running:
            with self._lock:
                symbols = list(self._symbols)

            for sym in symbols:
                if not self._running:
                    break
                try:
                    self._fetch_tick(sym)
                except Exception as exc:
                    log.debug("Feed tick error for %s: %s", sym, exc)
                time.sleep(0.2)  # stagger so 5 symbols finish within 1s

            time.sleep(max(0, TICK_SEC - len(symbols) * 0.2))

    def _fetch_tick(self, symbol: str):
        """Update live price from Kraken Ticker (last trade price)."""
        kraken_pair = get_kraken_pair(symbol)
        if not kraken_pair:
            return
        resp = requests.get(
            KRAKEN_TICKER_URL,
            params={"pair": kraken_pair},
            timeout=3,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            return
        result = data.get("result", {})
        for key, info in result.items():
            last_price = float(info["c"][0])   # "c" = last trade closed [price, qty]
            with self._lock:
                if symbol in self._symbols:
                    self._prices[symbol] = last_price
            log.debug("Tick %s = %.6f", symbol, last_price)
            break

    def _poll_symbol(self, symbol: str):
        kraken_pair = get_kraken_pair(symbol)
        if kraken_pair:
            candles = self._poll_kraken(symbol, kraken_pair)
        else:
            pool = get_pool_address(symbol)
            if not pool:
                return
            candles = self._poll_gecko(symbol, pool)

        self._apply_candles(symbol, candles)

    def _poll_gecko(self, symbol: str, pool: str) -> list:
        try:
            resp = requests.get(
                GECKO_URL.format(pool=pool),
                headers={"Accept": "application/json"},
                params={"aggregate": 1, "limit": 5, "currency": "usd"},
                timeout=15,
            )
            if resp.status_code == 429:
                log.debug("Feed: rate limited for %s — will retry next cycle", symbol)
                return []
            resp.raise_for_status()
            return resp.json()["data"]["attributes"].get("ohlcv_list", [])
        except Exception as exc:
            log.debug("Feed: poll failed for %s: %s", symbol, exc)
            return []

    def _poll_kraken(self, symbol: str, pair: str) -> list:
        try:
            resp = requests.get(
                "https://api.kraken.com/0/public/OHLC",
                params={"pair": pair, "interval": 1},
                timeout=15,
            )
            resp.raise_for_status()
            data   = resp.json()
            if data.get("error"):
                return []
            result   = data.get("result", {})
            rows_raw = next((v for k, v in result.items() if k != "last"), [])
            # Kraken row: [time, open, high, low, close, vwap, volume, count]
            # Keep last 5 bars; convert to [ts, open, high, low, close, volume]
            return [
                [int(r[0]), float(r[1]), float(r[2]),
                 float(r[3]), float(r[4]), float(r[6])]
                for r in rows_raw[-5:]
            ]
        except Exception as exc:
            log.debug("Feed: Kraken poll failed for %s: %s", symbol, exc)
            return []

    def _apply_candles(self, symbol: str, candles: list):
        if not candles:
            return
        latest = candles[-1]
        ts     = int(latest[0])

        with self._lock:
            last_seen = self._last_ts.get(symbol, 0)
            # Update live price from the most recent bar (even if in-progress)
            self._prices[symbol] = float(latest[4])   # close

            if ts > last_seen:
                # New confirmed bar(s) — add all bars with ts > last_seen
                for bar in candles:
                    bar_ts = int(bar[0])
                    if bar_ts > last_seen:
                        candle = {
                            "open":   float(bar[1]),
                            "high":   float(bar[2]),
                            "low":    float(bar[3]),
                            "close":  float(bar[4]),
                            "volume": float(bar[5]),
                        }
                        self._buffers[symbol].append(candle)

                self._last_ts[symbol] = ts
                self._ready[symbol]   = True
                log.debug("Feed: new bar %s @ ts=%d close=%.6f", symbol, ts, float(latest[4]))


# ── simulated feed for backtesting ───────────────────────────────────────────

class SimulatedFeed:
    """Replays historical candles bar-by-bar."""

    def __init__(self, candles_by_symbol: dict[str, list[dict]]):
        self._candles = candles_by_symbol
        self._idx     = {sym: 0 for sym in candles_by_symbol}
        self._lock    = threading.Lock()

    def pop_ready(self) -> dict[str, list[dict]]:
        result = {}
        with self._lock:
            for sym, candles in self._candles.items():
                i = self._idx[sym]
                if i < len(candles):
                    result[sym] = candles[: i + 1]
                    self._idx[sym] = i + 1
        return result

    def last_price(self, symbol: str) -> float:
        with self._lock:
            i = self._idx.get(symbol, 0)
            c = self._candles.get(symbol, [])
            return c[i - 1]["close"] if i > 0 else 0.0

    def active_symbols(self) -> list[str]:
        return list(self._candles.keys())

    def start(self): pass
    def stop(self):  pass
