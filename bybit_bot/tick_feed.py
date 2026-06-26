"""OKX WebSocket tick feed — replaces REST polling in data_feed.py.

Connects to OKX public WebSocket and subscribes to the trades channel for each
symbol.  Every individual trade fires an async callback in ~10-50ms (vs the
current 1-second REST poll + up to 60-second bar lag).

Usage:
    feed = TickFeed(symbols=["BTC-USDT-PERP", "ETH-USDT-PERP"])
    feed.on_tick = my_async_callback   # async def my_async_callback(symbol, tick)
    asyncio.run(feed.run())

Tick dict schema:
    {
        "symbol":    "BTC",           # short symbol
        "price":     62543.1,         # trade price
        "qty":       0.003,           # trade size
        "side":      "buy"|"sell",    # aggressor side
        "ts":        1719187200.123,  # Unix timestamp (seconds)
    }
"""
import asyncio
import json
import logging
import time
from collections import defaultdict
from typing import Callable, Awaitable

log = logging.getLogger("drift.tick_feed")

# OKX public WebSocket endpoint (no auth needed for market data)
OKX_WS_URL = "wss://ws.okx.com:8443/ws/v5/public"

# Map short symbol → OKX instrument ID for the trades channel
_INST_MAP = {
    "BTC":  "BTC-USDT-SWAP",
    "ETH":  "ETH-USDT-SWAP",
    "SOL":  "SOL-USDT-SWAP",
    "DOGE": "DOGE-USDT-SWAP",
    "XRP":  "XRP-USDT-SWAP",
}
# Reverse: inst_id → short symbol
_INST_REV = {v: k for k, v in _INST_MAP.items()}


class TickFeed:
    """
    Async WebSocket tick feed for OKX perpetual swaps.

    Attributes
    ----------
    on_tick : async callable(symbol: str, tick: dict) | None
        Called on every incoming trade tick.  Set before calling run().
    """

    def __init__(self, symbols: list[str]):
        self.symbols: list[str] = symbols
        self.on_tick: Callable[[str, dict], Awaitable[None]] | None = None

        # last known price per symbol (thread-safe read, asyncio-write)
        self._last_price: dict[str, float] = {}
        # tick counters for monitoring
        self._tick_count: dict[str, int] = defaultdict(int)
        self._running = False
        self._ws = None

    def last_price(self, symbol: str) -> float:
        return self._last_price.get(symbol, 0.0)

    def tick_count(self, symbol: str) -> int:
        return self._tick_count.get(symbol, 0)

    async def run(self):
        """Connect and stream ticks forever, reconnecting on drop."""
        self._running = True
        while self._running:
            try:
                await self._connect_and_stream()
            except Exception as exc:
                log.warning("TickFeed: connection lost (%s), reconnecting in 3s…", exc)
                await asyncio.sleep(3)

    async def stop(self):
        self._running = False
        if self._ws:
            await self._ws.close()

    # ── internal ──────────────────────────────────────────────────────────────

    async def _connect_and_stream(self):
        try:
            import websockets
        except ImportError:
            raise RuntimeError("pip install websockets")

        log.info("TickFeed: connecting to %s", OKX_WS_URL)
        async with websockets.connect(
            OKX_WS_URL,
            ping_interval=20,
            ping_timeout=10,
            close_timeout=5,
        ) as ws:
            self._ws = ws
            log.info("TickFeed: connected — subscribing to %d symbols", len(self.symbols))
            await self._subscribe(ws)

            last_msg_ts = time.monotonic()
            async for raw in ws:
                last_msg_ts = time.monotonic()
                try:
                    msg = json.loads(raw)
                    await self._handle(msg)
                except Exception as exc:
                    log.debug("TickFeed: parse error: %s", exc)

                # Stale-feed guard: if no real tick in 60s, force reconnect
                if time.monotonic() - last_msg_ts > 60:
                    log.warning("TickFeed: no data for 60s — forcing reconnect")
                    break

    async def _subscribe(self, ws):
        args = [
            {"channel": "trades", "instId": _INST_MAP[sym]}
            for sym in self.symbols
            if sym in _INST_MAP
        ]
        msg = json.dumps({"op": "subscribe", "args": args})
        await ws.send(msg)
        log.info("TickFeed: subscribed to trades: %s", [a["instId"] for a in args])

    async def _handle(self, msg: dict):
        # OKX sends {"event": "subscribe"} acks and {"arg": ..., "data": [...]} ticks
        if "event" in msg:
            log.debug("TickFeed: event=%s", msg.get("event"))
            return

        data = msg.get("data", [])
        arg  = msg.get("arg", {})
        inst_id = arg.get("instId", "")
        symbol  = _INST_REV.get(inst_id, "")
        if not symbol:
            return

        for trade in data:
            # OKX trade fields: tradeId, instId, side, sz, px, ts
            price = float(trade.get("px", 0))
            qty   = float(trade.get("sz", 0))
            side  = trade.get("side", "buy")        # "buy" or "sell"
            ts    = int(trade.get("ts", 0)) / 1000  # ms → seconds

            if price <= 0:
                continue

            self._last_price[symbol] = price
            self._tick_count[symbol] += 1

            tick = {
                "symbol": symbol,
                "price":  price,
                "qty":    qty,
                "side":   side,
                "ts":     ts if ts > 0 else time.time(),
            }

            log.debug("TICK %s  %.4f  qty=%.6f  side=%s", symbol, price, qty, side)

            if self.on_tick:
                await self.on_tick(symbol, tick)
