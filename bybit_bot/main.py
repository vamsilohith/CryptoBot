"""Drift Tick-Driven Bot — main orchestration loop.

Architecture:
    OKX WebSocket ticks
      → MultiBarEngine (5s micro-bars)
      → MultiMomentumDetector (PEAK / TROUGH signals)
      → MultiCycleEngine (FLAT → LONG/SHORT → FLAT, re-entry same tick)
      → RL ExitAgent (PPO ONNX, <1ms inference)
      → executor.py (Drift paper trades)

Key changes vs prior bar-polling version:
    - Latency: 10-50ms (WebSocket tick) vs 1-60s (REST bar poll)
    - Exit timing: RL agent on every 5s bar vs fixed trail at 0.08%
    - Re-entry: immediate flip in same tick callback
    - ML: LightGBM (AUC 0.63-0.68) + 2hr auto-retrain vs static logistic regression

Safety: DRIFT_PAPER=true is enforced. Real keys in .env are never touched.
"""
import asyncio
import logging
import os
import sys
import time

import config
import discovery
import executor
import history
import ml_scorer
import dashboard_server
from drift_markets import get_tp_sl, get_horizon
from tick_feed import TickFeed
from micro_bar import MultiBarEngine
from momentum_detector import MultiMomentumDetector
from cycle_engine import MultiCycleEngine
from rl_exit.agent import ExitAgent

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt = "%H:%M:%S",
    handlers= [logging.StreamHandler(sys.stdout)],
)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
log = logging.getLogger("drift.main")

# ── per-symbol ML metrics (updated after training / retrain) ──────────────────
_auc_long:  dict[str, float] = {}
_auc_short: dict[str, float] = {}
_base_wr:   dict[str, float] = {}

# ── OKX candle fetcher (used by AutoRetrainer) ────────────────────────────────
_OKX_INST = {
    "BTC": "BTC-USDT-SWAP", "ETH": "ETH-USDT-SWAP",
    "SOL": "SOL-USDT-SWAP", "DOGE": "DOGE-USDT-SWAP", "XRP": "XRP-USDT-SWAP",
}

def _fetch_okx_candles(symbol: str, days: int = 7) -> list[dict]:
    """Fetch up to `days` × 1440 1m bars from OKX, paginating 300 bars at a time."""
    import requests, time as _time
    inst    = _OKX_INST.get(symbol, f"{symbol}-USDT-SWAP")
    target  = days * 24 * 60   # bars needed
    results: list[dict] = []
    before  = ""               # OKX pagination: `before` = oldest ts returned so far

    while len(results) < target:
        url = (f"https://www.okx.com/api/v5/market/history-candles"
               f"?instId={inst}&bar=1m&limit=300"
               + (f"&before={before}" if before else ""))
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        for row in data:
            results.append({
                "ts":     int(row[0]) / 1000,
                "open":   float(row[1]),
                "high":   float(row[2]),
                "low":    float(row[3]),
                "close":  float(row[4]),
                "volume": float(row[5]),
            })
        before = data[-1][0]   # oldest timestamp in this batch → page backwards
        if len(data) < 300:
            break              # no more history
        _time.sleep(0.2)       # respect OKX rate limit

    # Sort oldest-first (OKX returns newest-first per page)
    results.sort(key=lambda b: b["ts"])
    return results


# ── async trader adapter ──────────────────────────────────────────────────────

class AsyncTrader:
    """Wraps synchronous executor functions so cycle_engine can await them."""

    def __init__(self, tp_pct: dict, sl_pct: dict):
        self._tp = tp_pct
        self._sl = sl_pct

    async def open_position(self, symbol: str, side: str, size_usd: float,
                            price: float = 0.0, paper: bool = True):
        direction = "long" if side == "BUY" else "short"
        tp = self._tp.get(symbol, config.TP_PCT)
        sl = self._sl.get(symbol, config.SL_PCT)
        if direction == "long":
            fill = await asyncio.to_thread(
                executor.open_long, symbol, size_usd, price, tp_pct=tp, sl_pct=sl
            )
        else:
            fill = await asyncio.to_thread(
                executor.open_short, symbol, size_usd, price, tp_pct=tp, sl_pct=sl
            )
        if fill:
            # Register so close_by_symbol can find it later
            executor.register_position(symbol, {
                "direction":   direction,
                "entry_price": fill["fill_price"],
                "usdc_size":   fill["usdc_size"],
                "last_price":  fill["fill_price"],
                "open_time":   time.time(),
            })
            dashboard_server.record_open(symbol, fill, 0.0, tp, sl)

    async def close_position(self, symbol: str, price: float = 0.0,
                             paper: bool = True, reason: str = "exit"):
        # Capture position BEFORE close_by_symbol pops it
        pos = dict(executor._open_positions.get(symbol, {}))
        # Update the price in the executor registry so PnL is accurate
        if symbol in executor._open_positions and price > 0:
            executor._open_positions[symbol]["last_price"] = price
        fill = await asyncio.to_thread(executor.close_by_symbol, symbol)
        if fill and pos:
            dashboard_server.record_close(symbol, fill, pos, reason,
                                          fill.get("pnl_usdc", 0.0))


# ── ML scorer adapter (same interface as old predict()) ───────────────────────

class ScorerAdapter:
    """Wraps ml_scorer so cycle_engine can call .predict(symbol, bars)."""

    def predict(self, symbol: str, candles: list[dict]) -> dict:
        result = ml_scorer.predict(symbol, candles)
        return result if result else {"long": 0.0, "short": 0.0}


# ── main bot ──────────────────────────────────────────────────────────────────

class DriftBot:
    def __init__(self):
        self._symbols: list[str] = []
        self._tp_pct:  dict[str, float] = {}
        self._sl_pct:  dict[str, float] = {}
        self._retrainers: list[ml_scorer.AutoRetrainer] = []

        self._tick_feed:    TickFeed | None             = None
        self._bar_engine:   MultiBarEngine | None       = None
        self._momentum:     MultiMomentumDetector | None = None
        self._cycle_engine: MultiCycleEngine | None     = None
        self._exit_agent:   ExitAgent | None            = None
        self._trader:       AsyncTrader | None          = None

        self._tick_count:   int   = 0
        self._bar_count:    int   = 0
        self._start_ts:     float = time.time()
        self._last_prices:  dict[str, float] = {}   # updated every tick for dashboard
        self._initial_candles: dict[str, list[dict]] = {}  # saved for 1m ML seeding

    # ── discovery & training ──────────────────────────────────────────────────

    def _run_discovery(self) -> list[str]:
        log.info("=== Discovery cycle ===")
        if config.TEST_SYMBOLS:
            movers = config.TEST_SYMBOLS
            log.info("TEST_SYMBOLS override: %s", movers)
        else:
            movers = discovery.top_movers()

        if not movers:
            log.warning("Discovery: 0 Drift-listed movers")
            return self._symbols or []

        symbols = []
        for sym in movers:
            # Try OKX first (live feed), fall back to history cache
            candles = None
            try:
                candles = _fetch_okx_candles(sym, days=7)
                log.info("%s: %d bars from OKX", sym, len(candles))
            except Exception as exc:
                log.warning("%s: OKX fetch failed (%s) — trying history cache", sym, exc)

            if not candles or len(candles) < 200:
                path = history.fetch(sym)
                if path:
                    candles = history.load(sym)

            if not candles or len(candles) < 200:
                log.warning("%s: not enough bars (%d) — skip", sym, len(candles) if candles else 0)
                continue

            try:
                # Labels match the bot's RL exit floor/SL.
                # horizon=20 (20 min) gives enough time for 0.24% moves to materialize;
                # horizon=5 left base_wr≈0% (too few positive examples in quiet sessions).
                tp, sl, horizon = 0.24, 0.12, 20
                pkg = ml_scorer.train(sym, candles, verbose=True,
                                      tp_pct=tp, sl_pct=sl, horizon=horizon)
                m   = pkg["metrics"]
                _auc_long[sym]  = m.get("auc", 0.5)
                _auc_short[sym] = m.get("auc_short", 0.5)
                _base_wr[sym]   = m.get("base_wr", 0.0)
                self._tp_pct[sym] = tp
                self._sl_pct[sym] = sl
                log.info(
                    "%s LGBM: LONG AUC=%.3f base_wr=%.1f%% | SHORT AUC=%.3f",
                    sym, m["auc"], m["base_wr"] * 100, m.get("auc_short", 0)
                )
                symbols.append(sym)
                # Save last 300 1m candles for ML seeding at runtime
                self._initial_candles[sym] = candles[-300:]
            except Exception as exc:
                log.error("%s: training failed: %s", sym, exc)
                continue

        log.info("Active symbols: %s", symbols)
        return symbols

    # ── async tick callback ───────────────────────────────────────────────────

    async def _dashboard_loop(self):
        """Push balance + prices + open positions to dashboard every 2 seconds."""
        while True:
            try:
                balance = executor.get_balance()
                prices  = dict(self._last_prices)

                # Build positions snapshot from cycle_engine
                positions = {}
                if self._cycle_engine:
                    for sym in self._symbols:
                        pos = self._cycle_engine.position(sym)
                        if pos:
                            cur = prices.get(sym, pos.entry_price)
                            tp  = self._tp_pct.get(sym, config.TP_PCT)
                            sl  = self._sl_pct.get(sym, config.SL_PCT)
                            tp_price = pos.entry_price * (1 + tp / 100) if pos.direction == "long" else pos.entry_price * (1 - tp / 100)
                            sl_price = pos.entry_price * (1 - sl / 100) if pos.direction == "long" else pos.entry_price * (1 + sl / 100)
                            positions[sym] = {
                                "symbol":      sym,
                                "direction":   pos.direction,
                                "entry_price": pos.entry_price,
                                "usdc_size":   pos.size_usd,
                                "tp_price":    tp_price,
                                "sl_price":    sl_price,
                                "tp_pct":      tp,
                                "sl_pct":      sl,
                                "open_time":   pos.entry_ts,
                                "prob":        0.0,
                                "high_water":  pos.entry_price,
                            }

                dashboard_server.update_state(
                    balance   = balance,
                    positions = positions,
                    prices    = prices,
                )
            except Exception as exc:
                log.debug("dashboard_loop error: %s", exc)
            await asyncio.sleep(2)

    async def _on_tick(self, symbol: str, tick: dict):
        """Called by TickFeed for every trade.  Hot path — must be fast."""
        self._tick_count += 1
        price = tick["price"]
        self._last_prices[symbol] = price

        # Intra-tick SL guard only — fires at -0.12% to prevent bar-close slippage.
        # TP is intentionally removed here: the RL agent (fee floor 0.24%) decides
        # all profitable exits. A tick-level TP at 0.15% would fire before the RL
        # floor and force every win to exit below break-even.
        if self._cycle_engine and self._cycle_engine.position(symbol) is not None:
            from rl_exit.agent import RULE_SL_PCT, FEE_FLOOR_PCT
            await self._cycle_engine.on_tick_price(
                symbol, price,
                sl_pct = abs(RULE_SL_PCT),          # 0.12% — hard floor on losses
                tp_pct = FEE_FLOOR_PCT + 0.50,      # 0.74% — safety ceiling only, RL exits first
            )

        closed_bar = self._bar_engine.on_tick(
            symbol  = symbol,
            price   = price,
            qty     = tick["qty"],
            side    = tick["side"],
            ts      = tick["ts"],
        )

        if closed_bar is None:
            return  # still accumulating current 5s bar

        self._bar_count += 1

        # Momentum detection on the closed bar
        sig = self._momentum.on_bar(symbol, closed_bar)

        # Log first few bars for verification
        if self._bar_count <= 10 or self._bar_count % 60 == 0:
            log.info(
                "BAR#%d %s  close=%.4f  vel=%+.4f  acc=%+.4f  bp=%.2f  rsi=%.1f  mom=%s",
                self._bar_count, symbol,
                closed_bar["close"], closed_bar["velocity"],
                closed_bar["acceleration"], closed_bar["buy_pressure"],
                closed_bar["rsi"], sig.kind,
            )

        # Cycle engine decides open / hold / exit / flip
        await self._cycle_engine.on_bar(symbol, closed_bar, sig)

    # ── main async run ────────────────────────────────────────────────────────

    async def run_async(self):
        log.info("Drift Tick Bot starting (paper=%s)", config.DRIFT_PAPER)
        dashboard_server.start(port=config.DASHBOARD_PORT, paper=config.DRIFT_PAPER)

        # Attach log handler so all log lines appear in the dashboard log panel
        logging.getLogger().addHandler(dashboard_server.log_handler())

        start_balance = executor.get_balance()
        log.info("Starting balance: $%.2f USDC", start_balance)
        dashboard_server.set_start_balance(start_balance, self._start_ts)

        # Discovery + training (blocking, runs once at startup)
        self._symbols = await asyncio.to_thread(self._run_discovery)
        if not self._symbols:
            log.error("No symbols after discovery — exiting")
            return

        # Push watchlist to dashboard
        thresholds = {s: config.ML_THRESHOLD for s in self._symbols}
        dashboard_server.update_watchlist(self._symbols, thresholds)

        # Build pipeline components
        self._exit_agent   = ExitAgent()
        self._bar_engine   = MultiBarEngine(self._symbols)
        self._momentum     = MultiMomentumDetector(self._symbols)
        self._trader       = AsyncTrader(self._tp_pct, self._sl_pct)
        self._cycle_engine = MultiCycleEngine(
            symbols    = self._symbols,
            ml_scorer  = ScorerAdapter(),
            exit_agent = self._exit_agent,
            trader     = self._trader,
        )

        # Seed each symbol's 1m bar buffer with historical OKX candles.
        # This gives the LightGBM model 300 warm candles from the moment trading starts.
        for sym in self._symbols:
            bars = self._initial_candles.get(sym, [])
            if bars:
                self._cycle_engine.seed_1m_bars(sym, bars)
                log.info("%s: seeded %d 1m bars for ML inference", sym, len(bars))

        # Start auto-retrainers (2hr background threads)
        for sym in self._symbols:
            r = ml_scorer.AutoRetrainer(
                sym,
                fetch_fn = lambda s=sym: _fetch_okx_candles(s, days=7),
            )
            r.start()
            self._retrainers.append(r)

        # Build and wire tick feed
        self._tick_feed         = TickFeed(symbols=self._symbols)
        self._tick_feed.on_tick = self._on_tick

        log.info("Starting OKX WebSocket feed for: %s", self._symbols)
        log.info("RL exit agent: ONNX=%s", self._exit_agent.using_onnx)

        # Run tick feed + dashboard updater concurrently
        try:
            await asyncio.gather(
                self._tick_feed.run(),
                self._dashboard_loop(),
            )
        except asyncio.CancelledError:
            pass
        finally:
            for r in self._retrainers:
                r.stop()
            log.info("Bot stopped.")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    if not config.DRIFT_PAPER and not config.WALLET_PRIVATE_KEY:
        print("\nERROR: WALLET_PRIVATE_KEY not set in bybit_bot/.env")
        sys.exit(1)

    bot = DriftBot()
    try:
        asyncio.run(bot.run_async())
    except KeyboardInterrupt:
        log.info("Interrupted — shutting down")


if __name__ == "__main__":
    main()
