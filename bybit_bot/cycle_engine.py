"""Cycle Engine — FLAT / LONG / SHORT state machine.

Wires together the full tick pipeline:
    tick_feed → micro_bar → momentum_detector → rl_exit → order execution

Key design:
    - All processing runs inside one asyncio callback: zero threading, zero locks.
    - Exit and re-entry happen in the SAME tick callback — no gap between close and flip.
    - RL exit agent runs on EVERY closed micro-bar (every 5 seconds) while in a position.
    - Momentum detector gates new entries — only opens when a TROUGH (long) or PEAK (short)
      is confirmed AND RSI confirms mean-reversion.
    - LightGBM scorer (upgraded ml_scorer) provides secondary confirmation for entry.

State machine:
    FLAT → LONG  when momentum=TROUGH AND lgbm_long_prob > ENTRY_THRESH
    FLAT → SHORT when momentum=PEAK   AND lgbm_short_prob > ENTRY_THRESH
    LONG → FLAT  when rl_agent.should_exit() OR sl_hit OR max_hold_timeout
    SHORT→ FLAT  when rl_agent.should_exit() OR sl_hit OR max_hold_timeout
    LONG → SHORT and SHORT → LONG are allowed (flip in same tick, skip FLAT)

Paper mode: DRIFT_PAPER env var must be "true". All orders go through DriftTrader
which is already wired to paper account (no live money risk).
"""
from __future__ import annotations
import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum, auto

log = logging.getLogger("drift.cycle_engine")

# ── constants ─────────────────────────────────────────────────────────────────

ENTRY_THRESH_LONG  = 0.33   # LightGBM long_prob must exceed break-even WR (0.12/0.36=33%)
ENTRY_THRESH_SHORT = 0.33   # LightGBM short_prob must exceed break-even WR (0.12/0.36=33%)
MAX_HOLD_SECONDS   = 300    # 5 minutes hard cap — needs time to reach 0.24% target
LEVERAGE_USD       = 100.0  # base trade size per position in USD (paper)
MAX_POSITION_USD   = 500.0  # hard cap per position

# Minimum PnL to allow a momentum-flip exit (round-trip fee=0.12%, need margin above)
# Below this, hold and let the RL agent's SL (-0.15%) close the position instead.
MIN_FLIP_PROFIT    = 0.24   # % — matches FEE_FLOOR_PCT so flip wins cover fees (net 0.12%)

# Per-symbol position size multipliers (base $100 × mult, capped at $500)
_SIZE_MULT: dict[str, float] = {
    "BTC": 1.0, "ETH": 1.5, "SOL": 1.0, "DOGE": 3.0, "XRP": 2.0,
}

PAPER_MODE = os.getenv("DRIFT_PAPER", "true").lower() == "true"


class TradeState(Enum):
    FLAT  = auto()
    LONG  = auto()
    SHORT = auto()


@dataclass
class Position:
    symbol:      str
    direction:   str       # "long" | "short"
    entry_price: float
    entry_ts:    float
    size_usd:    float
    bars_held:   int = 0

    def pnl_pct(self, current_price: float) -> float:
        if self.entry_price <= 0:
            return 0.0
        raw = (current_price - self.entry_price) / self.entry_price * 100
        return raw if self.direction == "long" else -raw

    def held_seconds(self) -> float:
        return time.time() - self.entry_ts


class CycleEngine:
    """
    One instance per symbol.  Feed closed micro-bars via `on_bar()`.

    Parameters
    ----------
    symbol : str
    ml_scorer : object with .predict(symbol, candles) method
    exit_agent : ExitAgent
    trader : DriftTrader (or paper stub)
    """

    def __init__(self, symbol: str, ml_scorer, exit_agent, trader):
        self.symbol      = symbol
        self._scorer     = ml_scorer
        self._exit_agent = exit_agent
        self._trader     = trader

        self._state: TradeState = TradeState.FLAT
        self._position: Position | None = None

        # 5-second micro-bar cache (momentum / RL features)
        self._recent_bars: list[dict] = []
        self._MAX_BARS = 300

        # 1-minute candle buffer for LightGBM inference.
        # Pre-seeded from historical OKX candles; extended by live aggregation.
        self._1m_bars: list[dict] = []
        self._1M_BAR_MAX = 300
        self._1m_agg_open: float = 0.0
        self._1m_agg_high: float = 0.0
        self._1m_agg_low:  float = 0.0
        self._1m_agg_close: float = 0.0
        self._1m_agg_vol:  float = 0.0
        self._1m_micro_count: int = 0   # 5s bars accumulated for current 1m candle

        # Cooldown after SL hit — prevents immediate re-entry into the same noise that SL'd us
        self._last_sl_ts: float = 0.0
        self._SL_COOLDOWN_S: float = 30.0  # seconds to wait before re-entering after an SL

    def seed_1m_bars(self, bars: list[dict]) -> None:
        """Pre-populate 1m bar buffer from historical OKX candles at startup."""
        self._1m_bars = list(bars)[-self._1M_BAR_MAX:]

    def _aggregate_to_1m(self, bar: dict) -> None:
        """Accumulate 5s micro-bars into 1-minute candles (12 bars = 60s)."""
        if self._1m_micro_count == 0:
            self._1m_agg_open = bar["open"]
            self._1m_agg_high = bar["high"]
            self._1m_agg_low  = bar["low"]
            self._1m_agg_vol  = 0.0
        self._1m_agg_high  = max(self._1m_agg_high, bar["high"])
        self._1m_agg_low   = min(self._1m_agg_low,  bar["low"])
        self._1m_agg_close = bar["close"]
        self._1m_agg_vol  += bar.get("volume", 0.0)
        self._1m_micro_count += 1
        if self._1m_micro_count >= 12:   # 12 × 5s = 60s → close the 1m bar
            self._1m_bars.append({
                "open":   self._1m_agg_open,
                "high":   self._1m_agg_high,
                "low":    self._1m_agg_low,
                "close":  self._1m_agg_close,
                "volume": self._1m_agg_vol,
            })
            if len(self._1m_bars) > self._1M_BAR_MAX:
                self._1m_bars.pop(0)
            self._1m_micro_count = 0

    async def on_bar(self, bar: dict, momentum_signal) -> None:
        """Called on every closed micro-bar.  signal is a momentum_detector.Signal."""
        price = bar["close"]

        # Always update bar cache for scorer
        self._recent_bars.append(bar)
        if len(self._recent_bars) > self._MAX_BARS:
            self._recent_bars.pop(0)

        # Accumulate into 1m candle for LightGBM inference
        self._aggregate_to_1m(bar)

        if self._state == TradeState.FLAT:
            await self._try_entry(bar, momentum_signal)
        else:
            await self._manage_position(bar, momentum_signal)

    # ── entry logic ────────────────────────────────────────────────────────────

    def _ema(self, period: int) -> float:
        """EMA of recent bar closes over `period` bars."""
        bars = self._recent_bars[-period:]
        if not bars:
            return 0.0
        k = 2.0 / (period + 1)
        ema = bars[0]["close"]
        for b in bars[1:]:
            ema = b["close"] * k + ema * (1 - k)
        return ema

    async def _try_entry(self, bar: dict, sig) -> None:
        if len(self._recent_bars) < 20:
            return  # need 20 bars (100s) for RSI to stabilise before trading

        # Cooldown after SL — skip re-entry for 30s to avoid entering the same noise band
        elapsed = time.time() - self._last_sl_ts
        if elapsed < self._SL_COOLDOWN_S:
            log.info("%s entry blocked — SL cooldown %.0fs remaining",
                     self.symbol, self._SL_COOLDOWN_S - elapsed)
            return

        price = bar["close"]

        # Momentum signal is the primary gate.  ML scorer is advisory only
        # (ENTRY_THRESH=0.0 so prob>=0.0 always passes while AUC models mature).
        want_long  = sig.kind == "TROUGH" and sig.long_entry_ok
        want_short = sig.kind == "PEAK"   and sig.short_entry_ok

        if not (want_long or want_short):
            return

        # Trend filter — 15-minute lookback (180 bars × 5s) is robust against
        # dead-cat bounces and choppy ranging markets.  Falls back to 5-min (60 bars)
        # then EMA-20 during warmup.  Only block when the trend is clear (>0.15% gap).
        ref_price = 0.0
        TREND_THRESHOLD = 0.15   # % gap required to declare a trend
        if len(self._recent_bars) >= 180:
            ref_price = self._recent_bars[-180]["close"]   # price 15 minutes ago
        elif len(self._recent_bars) >= 60:
            ref_price = self._recent_bars[-60]["close"]    # price 5 minutes ago (fallback)
        elif len(self._recent_bars) >= 20:
            ref_price = self._ema(20)                      # EMA-20 early fallback

        if ref_price > 0:
            gap_pct      = (price - ref_price) / ref_price * 100
            in_downtrend = gap_pct < -TREND_THRESHOLD   # price clearly below ref
            in_uptrend   = gap_pct >  TREND_THRESHOLD   # price clearly above ref
        else:
            in_downtrend = in_uptrend = False

        if want_long and in_downtrend:
            log.info("%s LONG blocked — price %.4f < ref %.4f (downtrend)", self.symbol, price, ref_price)
            return
        if want_short and in_uptrend:
            log.info("%s SHORT blocked — price %.4f > ref %.4f (uptrend)", self.symbol, price, ref_price)
            return

        # LightGBM gate — uses proper 1m candles (pre-seeded + live aggregated).
        # Falls back to allowing entry when not enough 1m bars are available yet.
        try:
            probs = self._scorer.predict(self.symbol, self._1m_bars) if len(self._1m_bars) >= 100 else None
            long_prob  = probs.get("long",  0.0) if probs else 0.5
            short_prob = probs.get("short", 0.0) if probs else 0.5
        except Exception:
            long_prob = short_prob = 0.5

        if want_long:
            if long_prob < ENTRY_THRESH_LONG:
                log.info("%s LONG blocked by ML (prob=%.3f < %.2f)", self.symbol, long_prob, ENTRY_THRESH_LONG)
                return
            await self._open(price, "long", long_prob)
        elif want_short:
            if short_prob < ENTRY_THRESH_SHORT:
                log.info("%s SHORT blocked by ML (prob=%.3f < %.2f)", self.symbol, short_prob, ENTRY_THRESH_SHORT)
                return
            await self._open(price, "short", short_prob)

    async def _open(self, price: float, direction: str, prob: float) -> None:
        size = min(LEVERAGE_USD * _SIZE_MULT.get(self.symbol, 1.0), MAX_POSITION_USD)
        side = "BUY" if direction == "long" else "SELL"

        log.info(
            "OPEN %s %s  price=%.4f  prob=%.4f  size=$%.0f  paper=%s",
            self.symbol, direction.upper(), price, prob, size, PAPER_MODE,
        )
        try:
            await self._trader.open_position(
                symbol    = self.symbol,
                side      = side,
                size_usd  = size,
                price     = price,
                paper     = PAPER_MODE,
            )
        except Exception as exc:
            log.error("OPEN failed: %s", exc)
            return

        self._position = Position(
            symbol      = self.symbol,
            direction   = direction,
            entry_price = price,
            entry_ts    = time.time(),
            size_usd    = size,
        )
        self._state = TradeState.LONG if direction == "long" else TradeState.SHORT

    # ── position management ───────────────────────────────────────────────────

    async def _manage_position(self, bar: dict, sig) -> None:
        pos   = self._position
        price = bar["close"]

        pos.bars_held += 1
        pnl_pct = pos.pnl_pct(price)

        # Build RL exit state
        rl_state = {
            "pnl_pct":            pnl_pct,
            "velocity":           bar.get("velocity",     0.0),
            "acceleration":       bar.get("acceleration", 0.0),
            "buy_pressure":       bar.get("buy_pressure", 0.5),
            "rsi":                bar.get("rsi",          50.0),
            "time_elapsed_ratio": min(pos.held_seconds() / MAX_HOLD_SECONDS, 1.0),
            "vwap_dev":           bar.get("vwap_dev",     0.0),
        }

        # Decide exit
        rl_says_exit   = self._exit_agent.should_exit(rl_state, direction=pos.direction)
        timeout        = pos.held_seconds() >= MAX_HOLD_SECONDS

        # Momentum flip: if long and PEAK → exit signal, but only when profit covers fees.
        # Below MIN_FLIP_PROFIT let the RL agent's SL (-0.15%) handle it instead.
        flip_condition = (
            (pos.direction == "long"  and sig.kind == "PEAK")
            or (pos.direction == "short" and sig.kind == "TROUGH")
        )
        momentum_flip = flip_condition and pnl_pct >= MIN_FLIP_PROFIT

        should_exit = rl_says_exit or timeout or momentum_flip

        log.debug(
            "%s %s  pnl=%.3f%%  rl_exit=%s  timeout=%s  flip=%s",
            self.symbol, pos.direction, pnl_pct,
            rl_says_exit, timeout, momentum_flip,
        )

        if should_exit:
            reason = "rl" if rl_says_exit else ("timeout" if timeout else "flip")
            await self._close(price, pnl_pct, reason=reason)
            # Immediate re-entry on any exit — opens if the current signal is valid
            await self._try_entry(bar, sig)

    async def _close(self, price: float, pnl_pct: float, reason: str) -> None:
        if "sl" in reason:
            self._last_sl_ts = time.time()  # start cooldown — block re-entry for 30s
        pos = self._position
        log.info(
            "CLOSE %s %s  price=%.4f  pnl=%.3f%%  reason=%s",
            pos.symbol, pos.direction.upper(), price, pnl_pct, reason,
        )
        try:
            await self._trader.close_position(symbol=pos.symbol, price=price,
                                              paper=PAPER_MODE, reason=reason)
        except Exception as exc:
            log.error("CLOSE failed: %s", exc)

        self._position = None
        self._state    = TradeState.FLAT

    async def _try_flip(self, bar: dict, sig, new_dir: str) -> None:
        """Attempt immediate re-entry in opposite direction after close."""
        try:
            probs = self._scorer.predict(self.symbol, self._recent_bars)
        except Exception:
            return

        if new_dir == "long":
            prob = probs.get("long", 0.0)
            ok   = sig.long_entry_ok and prob >= ENTRY_THRESH_LONG
        else:
            prob = probs.get("short", 0.0)
            ok   = sig.short_entry_ok and prob >= ENTRY_THRESH_SHORT

        if ok:
            log.info("%s: FLIP → %s", self.symbol, new_dir.upper())
            await self._open(bar["close"], new_dir, prob)


class MultiCycleEngine:
    """Routes micro-bar events to per-symbol CycleEngines."""

    def __init__(self, symbols: list[str], ml_scorer, exit_agent, trader):
        self._engines: dict[str, CycleEngine] = {
            sym: CycleEngine(sym, ml_scorer, exit_agent, trader)
            for sym in symbols
        }

    def seed_1m_bars(self, symbol: str, bars: list[dict]) -> None:
        eng = self._engines.get(symbol)
        if eng:
            eng.seed_1m_bars(bars)

    async def on_bar(self, symbol: str, bar: dict, momentum_signal) -> None:
        eng = self._engines.get(symbol)
        if eng:
            await eng.on_bar(bar, momentum_signal)

    async def on_tick_price(self, symbol: str, price: float,
                            sl_pct: float, tp_pct: float) -> None:
        """Intra-tick SL/TP guard — fires before bar close to prevent slippage."""
        eng = self._engines.get(symbol)
        if not eng or eng._state == TradeState.FLAT or eng._position is None:
            return
        pnl = eng._position.pnl_pct(price)
        if pnl <= -abs(sl_pct):
            await eng._close(price, pnl, reason="sl_tick")
        elif pnl >= tp_pct:
            await eng._close(price, pnl, reason="tp_tick")

    def state(self, symbol: str) -> TradeState:
        eng = self._engines.get(symbol)
        return eng._state if eng else TradeState.FLAT

    def position(self, symbol: str) -> Position | None:
        eng = self._engines.get(symbol)
        return eng._position if eng else None
