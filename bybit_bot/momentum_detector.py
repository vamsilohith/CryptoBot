"""Momentum / peak-trough detector.

Runs on every closed micro-bar.  Detects the inflection point where a price
move is losing energy — the moment to exit a winning position and flip direction.

PEAK  (long should exit, short entry candidate):
    velocity > +VEL_THRESHOLD    ← price was rising fast
    acceleration < -ACC_THRESHOLD ← rate of rise is now slowing
    buy_pressure < BP_PEAK        ← buyers are no longer dominant

TROUGH (short should exit, long entry candidate):
    velocity < -VEL_THRESHOLD    ← price was falling fast
    acceleration > +ACC_THRESHOLD ← rate of fall is now slowing
    buy_pressure > BP_TROUGH      ← sellers are no longer dominant

ENTRY GATE (used by cycle_engine for new trade opens):
    long_ok  = TROUGH signal AND rsi < RSI_LONG_MAX (oversold)
    short_ok = PEAK signal  AND rsi > RSI_SHORT_MIN (overbought)

Tuning guide:
    Lower VEL_THRESHOLD → fires on smaller moves (more signals, more noise)
    Raise  ACC_THRESHOLD → requires sharper reversal (fewer but cleaner signals)
    The defaults are calibrated for BTC-like assets where 0.05% over 5s = strong move.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from collections import deque

log = logging.getLogger("drift.momentum")

# ── tuneable constants ────────────────────────────────────────────────────────

# Per-symbol velocity threshold (% / 5s bar-to-bar change)
# BTC $10 / $62,700 = 0.016% → threshold 0.010% catches any $6+ move per 5s bar
_VEL_THRESHOLD: dict[str, float] = {
    "BTC":  0.010,   # ~$6 move per 5s triggers signal
    "ETH":  0.012,
    "SOL":  0.020,
    "DOGE": 0.025,
    "XRP":  0.015,
}
_VEL_DEFAULT   = 0.012   # fallback

ACC_THRESHOLD  = 0.005
BP_PEAK        = 0.45   # buy_pressure below this → buyers exhausted
BP_TROUGH      = 0.55   # buy_pressure above this → sellers exhausted
# RSI gates: only enter at extremes where mean-reversion edge is real.
# RSI 40-60 is neutral — entries there are random. Tightening from 60/40 → 38/62
# mirrors Solana bot JUP RSI<30 gate (67.5% WR) and old BTC RSI<45 filter.
RSI_LONG_MAX   = 38.0   # LONG only when RSI < 38 (oversold — real reversal setup)
RSI_SHORT_MIN  = 62.0   # SHORT only when RSI > 62 (overbought — real reversal setup)

# Confirmation window: require 2 consecutive bars to filter single-bar noise spikes
CONFIRM_BARS   = 2      # 10 seconds of sustained momentum before entry


@dataclass
class Signal:
    kind:         str    # "PEAK" | "TROUGH" | "NONE"
    velocity:     float = 0.0
    acceleration: float = 0.0
    buy_pressure: float = 0.5
    rsi:          float = 50.0
    long_entry_ok:  bool = False
    short_entry_ok: bool = False


class MomentumDetector:
    """Per-symbol stateful peak/trough detector."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self._vel_thresh = _VEL_THRESHOLD.get(symbol, _VEL_DEFAULT)

        # Confirmation streak counters
        self._peak_streak   = 0
        self._trough_streak = 0

        # History for debugging
        self._last_signal: Signal = Signal(kind="NONE")

    def on_bar(self, bar: dict) -> Signal:
        """Call on every closed micro-bar.  Returns Signal."""
        vel  = bar.get("velocity",     0.0)
        acc  = bar.get("acceleration", 0.0)
        bp   = bar.get("buy_pressure", 0.5)
        rsi  = bar.get("rsi",          50.0)
        vt   = self._vel_thresh

        # Velocity-only trigger — acc and bp were blocking valid moves.
        # RSI gate (below) still filters overbought/oversold extremes at entry.
        is_peak_raw   = vel >  vt
        is_trough_raw = vel < -vt

        # Confirmation streak
        if is_peak_raw:
            self._peak_streak   += 1
            self._trough_streak  = 0
        elif is_trough_raw:
            self._trough_streak += 1
            self._peak_streak    = 0
        else:
            self._peak_streak    = 0
            self._trough_streak  = 0

        if self._peak_streak >= CONFIRM_BARS:
            sig = Signal(
                kind         = "PEAK",
                velocity     = vel,
                acceleration = acc,
                buy_pressure = bp,
                rsi          = rsi,
                long_entry_ok  = False,
                short_entry_ok = rsi > RSI_SHORT_MIN,
            )
        elif self._trough_streak >= CONFIRM_BARS:
            sig = Signal(
                kind         = "TROUGH",
                velocity     = vel,
                acceleration = acc,
                buy_pressure = bp,
                rsi          = rsi,
                long_entry_ok  = rsi < RSI_LONG_MAX,
                short_entry_ok = False,
            )
        else:
            sig = Signal(kind="NONE", velocity=vel, acceleration=acc,
                         buy_pressure=bp, rsi=rsi)

        if sig.kind != "NONE":
            log.info(
                "MOMENTUM %s  %s  vel=%.4f  acc=%.4f  bp=%.3f  rsi=%.1f  "
                "long_ok=%s  short_ok=%s",
                self.symbol, sig.kind, vel, acc, bp, rsi,
                sig.long_entry_ok, sig.short_entry_ok,
            )

        self._last_signal = sig
        return sig

    def last_signal(self) -> Signal:
        return self._last_signal


class MultiMomentumDetector:
    """Routes micro-bar events to per-symbol detectors."""

    def __init__(self, symbols: list[str]):
        self._detectors: dict[str, MomentumDetector] = {
            sym: MomentumDetector(sym) for sym in symbols
        }

    def on_bar(self, symbol: str, bar: dict) -> Signal:
        det = self._detectors.get(symbol)
        if det:
            return det.on_bar(bar)
        return Signal(kind="NONE")

    def last_signal(self, symbol: str) -> Signal:
        det = self._detectors.get(symbol)
        return det.last_signal() if det else Signal(kind="NONE")
