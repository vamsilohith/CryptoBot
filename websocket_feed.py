"""Multi-pair live price feed for the NEXUS SCALPER bot.

CoinbaseFeed streams ticker prices for many products over a single Coinbase
Advanced Trade WebSocket connection and keeps the last 100 closes per pair.
On startup it seeds each pair's history from the public REST candles endpoint
so the scorer can work immediately.

SimulatedFeed provides the same interface with an independent random-walk
stream per pair for fully offline end-to-end testing (no network, no keys).

Both expose:
    feed.pairs                  -> list of product ids
    feed.prices                 -> {pair: [close, ...]}
    feed.last_price             -> {pair: float|None}
    feed.prices_for(pair)       -> [close, ...]
    feed.last_price_for(pair)   -> float|None
and call on_price_cb(pair, price) on every tick.
"""

import json
import logging
import random
import threading
import time

import requests
import websocket

import config

log = logging.getLogger("nexus.feed")

MAX_PRICES = 100
RECONNECT_DELAY_SECONDS = 3

# Rough seed prices for the simulated feed so each coin looks plausible
_SIM_DEFAULTS = {
    "BTC-USD": 64000.0, "ETH-USD": 3100.0, "SOL-USD": 150.0, "XRP-USD": 0.52,
    "DOGE-USD": 0.12, "AVAX-USD": 28.0, "LINK-USD": 14.0, "LTC-USD": 80.0,
    "ADA-USD": 0.45, "DOT-USD": 6.5, "BCH-USD": 380.0, "UNI-USD": 9.0,
    "AAVE-USD": 95.0, "XLM-USD": 0.11, "ATOM-USD": 8.0, "ETC-USD": 26.0,
}


def _build_jwt():
    """Build a WebSocket JWT if API keys are configured; else None.

    The ticker channel is public, so the feed works unauthenticated too.
    """
    if not config.COINBASE_API_KEY_NAME or not config.COINBASE_PRIVATE_KEY:
        return None
    if "your-org-id" in config.COINBASE_API_KEY_NAME:
        return None
    try:
        from coinbase import jwt_generator

        return jwt_generator.build_ws_jwt(
            config.COINBASE_API_KEY_NAME, config.COINBASE_PRIVATE_KEY
        )
    except Exception:
        log.warning("Could not build WS JWT; subscribing unauthenticated")
        return None


class _BaseFeed:
    """Shared price storage for the two feed implementations.

    `prices[pair]` is the close series the scorer runs on; `last_price[pair]`
    is always the latest raw tick (used for TP/SL checks and order pricing).
    The base implementation treats every tick as its own bar (used by the
    fast simulated feed); CoinbaseFeed overrides this to build 1-minute bars.
    """

    def __init__(self, pairs, on_price_cb):
        self.pairs = list(pairs)
        self.on_price_cb = on_price_cb
        self.prices = {p: [] for p in self.pairs}
        self.last_price = {p: None for p in self.pairs}
        self._thread = None
        self._running = False

    def prices_for(self, pair):
        return self.prices.get(pair, [])

    def last_price_for(self, pair):
        return self.last_price.get(pair)

    def _fire(self, pair, price):
        if self.on_price_cb:
            try:
                self.on_price_cb(pair, price)
            except Exception:
                log.exception("on_price callback raised")

    def _push_price(self, pair, price):
        if pair not in self.prices:
            return
        self.last_price[pair] = price
        series = self.prices[pair]
        series.append(price)
        if len(series) > MAX_PRICES:
            del series[: len(series) - MAX_PRICES]
        self._fire(pair, price)


class CoinbaseFeed(_BaseFeed):
    """Streams live ticker prices for many products over one WebSocket."""

    def __init__(self, pairs, on_price_cb):
        super().__init__(pairs, on_price_cb)
        self._ws = None
        self._bar_minute = {}      # pair -> minute index of the forming bar
        self._now = time.time      # injectable for tests

    def _push_price(self, pair, price):
        """Fold ticks into 1-minute close bars so the scorer sees the same
        timeframe it was designed for (not per-second noise)."""
        if pair not in self.prices:
            return
        self.last_price[pair] = price
        minute = int(self._now() // 60)
        series = self.prices[pair]
        if series and self._bar_minute.get(pair) == minute:
            series[-1] = price                 # update the forming bar's close
        else:
            self._bar_minute[pair] = minute
            series.append(price)               # roll into a new 1-minute bar
            if len(series) > MAX_PRICES:
                del series[: len(series) - MAX_PRICES]
        self._fire(pair, price)

    # -- history seeding ----------------------------------------------------

    def seed_history(self):
        for pair in self.pairs:
            self._seed_pair(pair)

    def _seed_pair(self, pair):
        end = int(time.time())
        start = end - 100 * 60
        url = (
            f"{config.REST_URL}/api/v3/brokerage/market/products/{pair}/candles"
        )
        params = {"start": str(start), "end": str(end), "granularity": "ONE_MINUTE"}
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            candles = response.json().get("candles", [])
            candles.sort(key=lambda c: int(c["start"]))  # oldest first
            closes = [float(c["close"]) for c in candles]
            if closes:
                self.prices[pair] = closes[-MAX_PRICES:]
                self.last_price[pair] = self.prices[pair][-1]
            else:
                log.warning("Candle seed returned no data for %s", pair)
        except Exception:
            log.warning("Failed to seed %s; will fill from WS", pair)

    # -- websocket lifecycle ------------------------------------------------

    def start(self):
        self._running = True
        self.seed_history()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    def _run_loop(self):
        while self._running:
            try:
                self._ws = websocket.WebSocketApp(
                    config.WS_URL,
                    on_open=self._on_open,
                    on_message=self._on_message,
                    on_error=self._on_error,
                    on_close=self._on_close,
                )
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception:
                log.exception("WebSocket crashed")
            if self._running:
                log.info("Reconnecting in %ds...", RECONNECT_DELAY_SECONDS)
                time.sleep(RECONNECT_DELAY_SECONDS)

    def _subscribe_message(self):
        message = {
            "type": "subscribe",
            "channel": "ticker",
            "product_ids": self.pairs,
        }
        jwt = _build_jwt()
        if jwt:
            message["jwt"] = jwt
        return json.dumps(message)

    def _on_open(self, ws):
        log.info("WebSocket connected to %s (%d pairs)", config.WS_URL, len(self.pairs))
        ws.send(self._subscribe_message())

    def _on_message(self, ws, raw):
        try:
            message = json.loads(raw)
        except (ValueError, TypeError):
            return
        if message.get("type") == "error":
            log.error("WS error message: %s", message.get("message"))
            return
        for event in message.get("events") or []:
            for tick in event.get("tickers") or []:
                pair = tick.get("product_id")
                if pair not in self.prices:
                    continue
                try:
                    price = float(tick["price"])
                except (KeyError, ValueError, TypeError):
                    continue
                self._push_price(pair, price)

    def _on_error(self, ws, error):
        log.warning("WebSocket error: %s", error)

    def _on_close(self, ws, status_code, message):
        log.info("WebSocket closed (%s %s)", status_code, message)


class SimulatedFeed(_BaseFeed):
    """Random-walk feed (one independent walk per pair) for offline testing."""

    def __init__(self, pairs, on_price_cb, tick_interval=0.25,
                 drift=0.0004, volatility=0.0035, seed=None, start_prices=None):
        super().__init__(pairs, on_price_cb)
        self.tick_interval = tick_interval
        self.drift = drift
        self.volatility = volatility
        self._rng = random.Random(seed)
        start_prices = start_prices or {}
        self._cur = {
            p: float(start_prices.get(p, _SIM_DEFAULTS.get(p, 100.0)))
            for p in self.pairs
        }

    def seed_history(self):
        for pair in self.pairs:
            price = self._cur[pair]
            history = []
            for _ in range(MAX_PRICES):
                price *= 1 + self._rng.gauss(self.drift, self.volatility)
                history.append(price)
            self.prices[pair] = history
            self.last_price[pair] = history[-1]
            self._cur[pair] = price

    def start(self):
        self._running = True
        self.seed_history()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _run_loop(self):
        while self._running:
            for pair in self.pairs:
                price = self._cur[pair] * (
                    1 + self._rng.gauss(self.drift, self.volatility)
                )
                self._cur[pair] = price
                self._push_price(pair, price)
            time.sleep(self.tick_interval)
