"""Price feeds for the Solana momentum bot.

Two live feeds are available:
  - JupiterFeed (default): bootstraps 109 historical bars from GeckoTerminal
    (one token at a time, 90 s gap between tokens to stay under rate limits),
    then switches to Jupiter Price API v2 for live 1-min ticks — a single
    HTTP request covers all 5 tokens with no rate limit risk.
  - GeckoTerminalFeed (legacy): polls GeckoTerminal OHLCV every 30 s. Kept
    for reference; hits free-tier 429 limits when 5+ tokens poll together.
  - SimulatedFeed: serves pre-loaded CSV data; used by tests and --simulate.
"""

import csv as _csv
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import requests

log = logging.getLogger("solana.feed")

GECKO_OHLCV_URL = (
    "https://api.geckoterminal.com/api/v2/networks/solana/pools/{pool}/ohlcv/minute"
)
POLL_INTERVAL      = 30   # seconds between polls (GeckoTerminalFeed)
MAX_BARS           = 100  # rolling window kept per symbol
FAST_POLL_INTERVAL = 2    # seconds between Jupiter fast-price polls
_HEADERS           = {"Accept": "application/json"}

JUPITER_PRICE_URL = "https://api.jup.ag/price/v2"


@dataclass
class _SymbolState:
    prices: list = field(default_factory=list)   # 1-min close history (oldest first)
    candles: list = field(default_factory=list)  # full OHLCV dicts (oldest first)
    last_price: float = 0.0                       # latest raw price (for TP/SL checks)
    last_bar_ts: int   = 0                        # unix timestamp of last stored bar
    bar_high: float    = 0.0                      # rolling max price in current bar window
    bar_low: float     = float("inf")             # rolling min price in current bar window
    cg_failures: int   = 0                        # consecutive CoinGecko poll failures


class GeckoTerminalFeed:
    """Background poller that maintains 1-minute bar history per symbol.

    Usage:
        feed = GeckoTerminalFeed(pair_configs)
        feed.start()
        # … wait ~60 s for first bars to accumulate …
        prices = feed.prices_for("JTO")   # list of floats, oldest first
        price  = feed.last_price_for("JTO")
        feed.stop()
    """

    def __init__(self, pair_configs: list, callback: Optional[Callable] = None):
        self._pairs   = pair_configs           # list[PairConfig]
        self._state   = {p.symbol: _SymbolState() for p in pair_configs}
        self._callback = callback
        self._running  = False
        self._thread   = None
        self._lock     = threading.Lock()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True, name="gecko-feed")
        self._thread.start()
        log.info("GeckoTerminal feed started for %s", [p.symbol for p in self._pairs])

    def stop(self):
        self._running = False

    def prices_for(self, symbol: str) -> list:
        with self._lock:
            return list(self._state[symbol].prices)

    def candles_for(self, symbol: str) -> list:
        """Return full OHLCV candle dicts (oldest first) for the ML scorer."""
        with self._lock:
            return list(self._state[symbol].candles)

    def last_price_for(self, symbol: str) -> float:
        with self._lock:
            return self._state[symbol].last_price

    def bar_count(self, symbol: str) -> int:
        with self._lock:
            return len(self._state[symbol].prices)

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _run(self):
        while self._running:
            self._poll_all()
            time.sleep(POLL_INTERVAL)

    def _poll_all(self):
        for pair in self._pairs:
            try:
                self._poll_pair(pair)
            except Exception as exc:
                log.warning("Poll failed for %s: %s", pair.symbol, exc)
            time.sleep(3)   # stagger requests to stay under GeckoTerminal free-tier rate limit

    def _poll_pair(self, pair):
        url = GECKO_OHLCV_URL.format(pool=pair.pool_address)
        resp = requests.get(
            url,
            headers=_HEADERS,
            params={"aggregate": 1, "limit": 100, "currency": "usd"},
            timeout=12,
        )
        resp.raise_for_status()

        attrs    = resp.json()["data"]["attributes"]
        candles  = attrs.get("ohlcv_list", [])  # [[ts, o, h, l, c, vol], …]
        if not candles:
            return

        # GeckoTerminal returns oldest-first.  The last candle is the still-
        # open current minute — skip it; use only closed bars.
        closed = candles[:-1]
        latest_close = float(candles[-1][4])

        with self._lock:
            state = self._state[pair.symbol]
            state.last_price = latest_close

            for ts, o, h, l, close, vol in closed:
                ts = int(ts)
                if ts > state.last_bar_ts:
                    state.prices.append(float(close))
                    state.candles.append({
                        "open":   float(o),
                        "high":   float(h),
                        "low":    float(l),
                        "close":  float(close),
                        "volume": float(vol),
                    })
                    if len(state.prices) > MAX_BARS:
                        state.prices  = state.prices[-MAX_BARS:]
                        state.candles = state.candles[-MAX_BARS:]
                    state.last_bar_ts = ts

        if self._callback:
            self._callback(pair.symbol, self.prices_for(pair.symbol))


# ---------------------------------------------------------------------------
# Simulated feed — used by tests and the backtester
# ---------------------------------------------------------------------------

class SimulatedFeed:
    """Serves a pre-loaded price / candle list; no network calls, no threads."""

    def __init__(self, prices_by_symbol: dict,
                 candles_by_symbol: dict | None = None):
        self._prices  = {sym: list(p) for sym, p in prices_by_symbol.items()}
        self._candles = {sym: list(c) for sym, c in (candles_by_symbol or {}).items()}

    def prices_for(self, symbol: str) -> list:
        return list(self._prices.get(symbol, []))

    def candles_for(self, symbol: str) -> list:
        """Return full OHLCV dicts. Falls back to close-only synthetic candles."""
        if symbol in self._candles:
            return list(self._candles[symbol])
        # Synthetic fallback: construct candles from closes (no OHLCV in legacy mode)
        return [{"open": p, "high": p, "low": p, "close": p, "volume": 0.0}
                for p in self._prices.get(symbol, [])]

    def last_price_for(self, symbol: str) -> float:
        prices = self._prices.get(symbol, [])
        return prices[-1] if prices else 0.0

    def current_bar_high_for(self, symbol: str) -> float:
        """Return most recent candle high — used by live position management."""
        candles = self.candles_for(symbol)
        if candles:
            return candles[-1]["high"]
        return self.last_price_for(symbol)

    def current_bar_low_for(self, symbol: str) -> float:
        """Return most recent candle low — used by short position management."""
        candles = self.candles_for(symbol)
        if candles:
            return candles[-1]["low"]
        return self.last_price_for(symbol)

    def bar_count(self, symbol: str) -> int:
        return len(self._prices.get(symbol, []))

    def push(self, symbol: str, price: float):
        """Append a price and trim to MAX_BARS — for step-by-step backtest replay."""
        if symbol not in self._prices:
            self._prices[symbol] = []
        self._prices[symbol].append(price)
        if len(self._prices[symbol]) > MAX_BARS:
            self._prices[symbol] = self._prices[symbol][-MAX_BARS:]

    def start(self): pass
    def stop(self):  pass

    def wait_for_bar(self, timeout: float = 65.0) -> bool:
        return True


# ---------------------------------------------------------------------------
# Jupiter feed — bootstrap history from GeckoTerminal, then live via Jupiter
# ---------------------------------------------------------------------------

class JupiterFeed:
    """Two-phase Solana feed with zero recurring rate-limit risk.

    Phase 1 — Bootstrap (runs once at startup, sequential per token):
        One GeckoTerminal OHLCV call per token, with BOOTSTRAP_DELAY seconds
        between tokens so the free-tier rate limit clears.  Each successful
        call loads 109 closed bars (limit=110, skip open bar).  Retries up to
        BOOTSTRAP_RETRIES times with a 60-s back-off per token.

    Phase 2 — Live ticks (runs forever after bootstrap completes):
        One Jupiter Price API v2 call every LIVE_INTERVAL seconds covers ALL
        tokens in a single HTTP request — no per-token rate limit at all.
        Prices are assembled into synthetic 1-min OHLCV bars:
            open  = previous close
            high  = max(open, close)
            low   = min(open, close)
            volume = 0  (not available from price API)
        RSI, MACD, BB, EMA-spread features are close-price driven and remain
        accurate; body_ratio and volume features degrade gracefully to zero.
    """

    LIVE_INTERVAL   = 60    # seconds between CoinGecko bar-close polls
    COINGECKO_URL   = "https://api.coingecko.com/api/v3/simple/price"

    # CoinGecko slug for each symbol — used to batch all tokens in one call
    _CG_ID = {
        "JTO":    "jito-governance-token",
        "BONK":   "bonk",
        "JUP":    "jupiter-exchange-solana",
        "PYTH":   "pyth-network",
        "WIF":    "dogwifcoin",
        "DRIFT":  "drift-protocol",
        "KMNO":   "kamino",
        "POPCAT": "popcat",
        "RAY":    "raydium",
        "WBTC":   "wrapped-bitcoin",
    }

    def __init__(self, pair_configs: list, callback: Optional[Callable] = None):
        self._pairs    = pair_configs
        self._state    = {p.symbol: _SymbolState() for p in pair_configs}
        self._callback  = callback
        self._running  = False
        self._thread   = None
        self._lock          = threading.Lock()
        self._new_bar_event = threading.Event()
        self._mint_sym = {p.mint: p.symbol for p in pair_configs}
        # reverse mapping: coingecko_id → symbol
        self._cg_sym = {v: k for k, v in self._CG_ID.items() if k in self._state}

    # ── public interface ───────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True, name="jup-feed")
        self._thread.start()
        log.info("JupiterFeed started for %s", [p.symbol for p in self._pairs])

    def stop(self):
        self._running = False

    def wait_for_bar(self, timeout: float = 65.0) -> bool:
        """Block until a new 1-min bar closes, then return True. Returns False on timeout."""
        fired = self._new_bar_event.wait(timeout=timeout)
        self._new_bar_event.clear()
        return fired

    def prices_for(self, symbol: str) -> list:
        with self._lock:
            return list(self._state[symbol].prices)

    def candles_for(self, symbol: str) -> list:
        with self._lock:
            return list(self._state[symbol].candles)

    def last_price_for(self, symbol: str) -> float:
        with self._lock:
            return self._state[symbol].last_price

    def current_bar_high_for(self, symbol: str) -> float:
        """Running max price seen in the current 60-second bar window.

        Updated every FAST_POLL_INTERVAL seconds via Jupiter Price API.
        Used by _manage_positions to arm the trailing stop on intrabar spikes
        even when the 60-second bar hasn't closed yet.
        """
        with self._lock:
            s = self._state.get(symbol)
            return s.bar_high if s and s.bar_high > 0 else 0.0

    def current_bar_low_for(self, symbol: str) -> float:
        """Running min price seen in the current 60-second bar window.

        Updated every FAST_POLL_INTERVAL seconds via Jupiter Price API.
        Used by _manage_positions to check short trailing stop on intrabar dips.
        """
        with self._lock:
            s = self._state.get(symbol)
            if s and s.bar_low < float("inf"):
                return s.bar_low
            return 0.0

    def bar_count(self, symbol: str) -> int:
        with self._lock:
            return len(self._state[symbol].prices)

    # ── background threads ─────────────────────────────────────────────────

    def _run(self):
        self._bootstrap_all()
        # Fast price thread — polls Jupiter Price API every FAST_POLL_INTERVAL seconds.
        # Updates last_price and bar_high without touching the bar history.
        fast_t = threading.Thread(target=self._fast_run, daemon=True, name="jup-fast")
        fast_t.start()
        # Slow bar thread — CoinGecko every 60 s, closes the current 1-min bar.
        while self._running:
            self._poll_live()
            time.sleep(self.LIVE_INTERVAL)

    def _fast_run(self):
        """Poll Jupiter Price API every 2 s; update last_price + rolling bar_high."""
        while self._running:
            self._fast_poll()
            time.sleep(FAST_POLL_INTERVAL)

    def _fast_poll(self):
        """Single Jupiter Price API call covering all active tokens."""
        mint_to_sym = {p.mint: p.symbol for p in self._pairs if p.symbol in self._state}
        if not mint_to_sym:
            return
        try:
            resp = requests.get(
                JUPITER_PRICE_URL,
                params={"ids": ",".join(mint_to_sym)},
                timeout=5,
            )
            resp.raise_for_status()
            data = resp.json().get("data", {})
            for mint, info in data.items():
                sym = mint_to_sym.get(mint)
                if not sym:
                    continue
                price = float(info.get("price") or 0)
                if price <= 0:
                    continue
                with self._lock:
                    state = self._state[sym]
                    state.last_price = price
                    if price > state.bar_high:
                        state.bar_high = price
                    if price < state.bar_low:
                        state.bar_low = price
        except Exception as exc:
            log.debug("Fast price poll failed: %s", exc)

    def _bootstrap_all(self):
        """Load initial bar history for every pair, fastest source first."""
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        for pair in self._pairs:
            if not self._running:
                return
            loaded = self._bootstrap_from_csv(pair, data_dir)
            if not loaded:
                log.warning("Bootstrap %s: no CSV — will accumulate bars via live feed", pair.symbol)

    def _bootstrap_from_csv(self, pair, data_dir: str) -> bool:
        """Load the last MAX_BARS rows from {SYMBOL}_1m.csv if it exists.

        Returns True if at least 1 bar was loaded.
        """
        path = os.path.join(data_dir, f"{pair.symbol}_1m.csv")
        if not os.path.exists(path):
            return False
        try:
            rows = []
            timestamps = []
            with open(path, newline="", encoding="utf-8") as f:
                for row in _csv.DictReader(f):
                    c = float(row["close"])
                    rows.append({
                        "open":   float(row.get("open",   c)),
                        "high":   float(row.get("high",   c)),
                        "low":    float(row.get("low",    c)),
                        "close":  c,
                        "volume": float(row.get("volume", 0)),
                    })
                    ts_raw = row.get("timestamp", "")
                    if ts_raw:
                        timestamps.append(int(float(ts_raw)))
            if not rows:
                return False

            # GeckoTerminal CSVs are newest-first (descending timestamps).
            # Check freshness using the FIRST row = newest bar.
            if timestamps:
                newest_ts = timestamps[0]
                age_hours = (time.time() - newest_ts) / 3600
                if age_hours > 6:
                    log.warning(
                        "Bootstrap %s: CSV newest bar is %.1fh old — pool data stale, "
                        "skipping (will warm up from live bars, takes ~100 min)",
                        pair.symbol, age_hours,
                    )
                    return False

            # Take newest MAX_BARS bars (first rows in newest-first CSV) then
            # reverse to oldest-first so JupiterFeed can append new bars at the end.
            rows = list(reversed(rows[:MAX_BARS]))
            with self._lock:
                state = self._state[pair.symbol]
                state.prices  = [r["close"] for r in rows]
                state.candles = rows
                state.last_price  = 0.0  # forces first Jupiter bar to open at live price
                state.last_bar_ts = int(time.time()) - 120  # let first Jupiter poll add a bar
            log.info("Bootstrap %s: %d bars loaded from CSV", pair.symbol, len(rows))
            return True
        except Exception as exc:
            log.warning("Bootstrap %s CSV error: %s", pair.symbol, exc)
            return False

    def _poll_live(self):
        """Fetch all token prices from CoinGecko simple/price; append synthetic 1-min bars.

        One HTTP request covers all configured tokens — no per-token rate-limit.
        CoinGecko free tier allows ~30 req/min; at LIVE_INTERVAL=60s we use 1/min.
        """
        cg_ids = [self._CG_ID[sym] for sym in self._state if sym in self._CG_ID]
        if not cg_ids:
            log.warning("No CoinGecko IDs mapped for active symbols")
            return
        try:
            resp = requests.get(
                self.COINGECKO_URL,
                params={"ids": ",".join(cg_ids), "vs_currencies": "usd"},
                headers=_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            data   = resp.json()   # {coingecko_id: {"usd": price}, ...}
            now_ts = int(time.time())
            updated = []
            for cg_id, vals in data.items():
                symbol = self._cg_sym.get(cg_id)
                if not symbol or symbol not in self._state:
                    continue
                price = float(vals.get("usd") or 0)
                if price <= 0:
                    with self._lock:
                        state = self._state[symbol]
                        state.cg_failures += 1
                        if state.cg_failures >= 3:
                            log.warning("%-6s | CoinGecko returned price=0 (%d consecutive) "
                                        "— no new bar added", symbol, state.cg_failures)
                    continue
                with self._lock:
                    state = self._state[symbol]
                    state.cg_failures = 0  # reset on good price
                    prev  = state.last_price or price
                    state.last_price = price
                    # Keep bar_high/bar_low current (fast thread may have already updated)
                    if price > state.bar_high:
                        state.bar_high = price
                    if price < state.bar_low:
                        state.bar_low = price
                    if now_ts - state.last_bar_ts >= self.LIVE_INTERVAL:
                        # Use the true rolling high/low tracked by the fast thread,
                        # not just max/min(open, close) which misses intrabar spikes.
                        true_high = state.bar_high if state.bar_high > 0 else max(prev, price)
                        true_low  = state.bar_low  if state.bar_low < float("inf") else min(prev, price)
                        state.prices.append(price)
                        state.candles.append({
                            "open":   prev,
                            "high":   true_high,
                            "low":    true_low,
                            "close":  price,
                            "volume": 0.0,
                        })
                        if len(state.prices) > MAX_BARS:
                            state.prices  = state.prices[-MAX_BARS:]
                            state.candles = state.candles[-MAX_BARS:]
                        state.last_bar_ts = now_ts
                        self._new_bar_event.set()
                        state.bar_high    = price           # reset for the next bar window
                        state.bar_low     = float("inf")   # reset for the next bar window
                        updated.append(f"{symbol}={price:.6f}")
            if updated:
                log.info("Live tick: %s", "  ".join(updated))
            else:
                log.warning("Live tick: no prices in CoinGecko response (got %d ids)", len(data))
        except Exception as exc:
            log.warning("CoinGecko price poll failed: %s", exc)
            with self._lock:
                for state in self._state.values():
                    state.cg_failures += 1
                    if state.cg_failures >= 3:
                        log.warning("CoinGecko feed down (%d consecutive failures) — "
                                    "no new bars being added", state.cg_failures)
