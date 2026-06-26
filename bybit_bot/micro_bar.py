"""Micro-bar engine — builds 5-second OHLCV candles from raw trade ticks.

Each incoming tick updates the current 5-second bar.  When the bar closes, it
is appended to a ring buffer and rolling indicators are recomputed.

Rolling indicators per closed bar:
    velocity     — price % change over last bar vs 5 bars ago
    acceleration — change in velocity (is momentum speeding up or slowing?)
    buy_pressure — fraction of buy volume in last 20 ticks
    rsi_fast     — RSI(5) on 5-second close prices
    vwap_dev     — % deviation of current price from rolling VWAP

All values are stored on the bar dict and available to the momentum detector
and RL exit agent with zero additional computation on the hot path.

Thread safety: all public methods are called from the asyncio loop — no locks
needed as long as this runs in a single asyncio thread.
"""
import time
from collections import deque

BAR_SECONDS  = 5       # micro-bar resolution
BUFFER_SIZE  = 720     # keep last 720 bars = 60 minutes of 5s bars
RSI_PERIOD   = 5       # fast RSI on micro-bars
VWAP_WINDOW  = 60      # bars for rolling VWAP (~5 minutes)
TICK_WINDOW  = 20      # ticks for buy_pressure calculation
VEL_LAG      = 1       # bar-to-bar 5s change: catches $10 BTC moves immediately


class MicroBarEngine:
    """Per-symbol micro-bar builder.  Instantiate one per symbol."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self._bars: deque[dict] = deque(maxlen=BUFFER_SIZE)

        # Current in-progress bar
        self._bar_open_ts: float = 0.0
        self._bar_o = self._bar_h = self._bar_l = self._bar_c = 0.0
        self._bar_vol_buy  = 0.0
        self._bar_vol_sell = 0.0
        self._bar_started  = False

        # Rolling tick buffer for buy_pressure
        self._tick_buf: deque[dict] = deque(maxlen=TICK_WINDOW)

        # RSI state on micro-bar closes
        self._rsi_gains: deque[float] = deque(maxlen=RSI_PERIOD)
        self._rsi_losses: deque[float] = deque(maxlen=RSI_PERIOD)
        self._prev_close: float = 0.0

        # VWAP state
        self._vwap_buf: deque[dict] = deque(maxlen=VWAP_WINDOW)

    # ── public API ─────────────────────────────────────────────────────────────

    def on_tick(self, price: float, qty: float, side: str, ts: float) -> dict | None:
        """Feed a trade tick.  Returns closed bar dict if a new bar just finished, else None."""
        self._tick_buf.append({"price": price, "qty": qty, "side": side})

        bar_slot = int(ts // BAR_SECONDS) * BAR_SECONDS

        if not self._bar_started:
            self._start_bar(bar_slot, price)

        if bar_slot > self._bar_open_ts:
            # Current bar has closed — flush it and start new
            closed = self._flush_bar()
            self._start_bar(bar_slot, price)
            # Update with the closing tick on the new bar
            self._update_bar(price, qty, side)
            return closed

        self._update_bar(price, qty, side)
        return None

    def bars(self) -> list[dict]:
        """Return all closed bars (oldest first)."""
        return list(self._bars)

    def last_bar(self) -> dict | None:
        return self._bars[-1] if self._bars else None

    def n_bars(self) -> int:
        return len(self._bars)

    # ── internal ───────────────────────────────────────────────────────────────

    def _start_bar(self, ts: float, price: float):
        self._bar_open_ts  = ts
        self._bar_o        = price
        self._bar_h        = price
        self._bar_l        = price
        self._bar_c        = price
        self._bar_vol_buy  = 0.0
        self._bar_vol_sell = 0.0
        self._bar_started  = True

    def _update_bar(self, price: float, qty: float, side: str):
        self._bar_h = max(self._bar_h, price)
        self._bar_l = min(self._bar_l, price)
        self._bar_c = price
        if side == "buy":
            self._bar_vol_buy  += qty
        else:
            self._bar_vol_sell += qty

    def _flush_bar(self) -> dict:
        c = self._bar_c
        o = self._bar_o
        total_vol = self._bar_vol_buy + self._bar_vol_sell

        # buy_pressure from tick buffer
        tb = list(self._tick_buf)
        buy_v  = sum(t["qty"] for t in tb if t["side"] == "buy")
        all_v  = sum(t["qty"] for t in tb) or 1e-9
        buy_pressure = buy_v / all_v

        # RSI (fast, 5-bar)
        rsi = self._update_rsi(c)

        # velocity: % change close vs close 5 bars ago
        closes = [b["close"] for b in self._bars]
        if len(closes) >= VEL_LAG:
            ref = closes[-VEL_LAG]
            velocity = (c - ref) / ref * 100 if ref > 0 else 0.0
        else:
            velocity = 0.0

        # acceleration: velocity change vs previous bar
        prev_vel = self._bars[-1].get("velocity", 0.0) if self._bars else 0.0
        acceleration = velocity - prev_vel

        # VWAP deviation
        self._vwap_buf.append({"close": c, "volume": total_vol})
        vwap = self._rolling_vwap()
        vwap_dev = (c - vwap) / vwap * 100 if vwap > 0 else 0.0

        bar = {
            "ts":           self._bar_open_ts,
            "open":         o,
            "high":         self._bar_h,
            "low":          self._bar_l,
            "close":        c,
            "volume":       total_vol,
            "buy_pressure": buy_pressure,
            "velocity":     velocity,
            "acceleration": acceleration,
            "rsi":          rsi,
            "vwap_dev":     vwap_dev,
        }
        self._bars.append(bar)
        self._prev_close = c
        return bar

    def _update_rsi(self, close: float) -> float:
        if self._prev_close == 0:
            return 50.0
        diff = close - self._prev_close
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        self._rsi_gains.append(gain)
        self._rsi_losses.append(loss)
        if len(self._rsi_gains) < RSI_PERIOD:
            return 50.0
        avg_gain = sum(self._rsi_gains) / RSI_PERIOD
        avg_loss = sum(self._rsi_losses) / RSI_PERIOD
        if avg_loss < 1e-10:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def _rolling_vwap(self) -> float:
        buf = list(self._vwap_buf)
        total_pv  = sum(b["close"] * b["volume"] for b in buf)
        total_vol = sum(b["volume"] for b in buf) or 1e-9
        return total_pv / total_vol


# ── multi-symbol container ────────────────────────────────────────────────────

class MultiBarEngine:
    """Holds one MicroBarEngine per symbol.  Single entry point for the bot."""

    def __init__(self, symbols: list[str]):
        self._engines: dict[str, MicroBarEngine] = {
            sym: MicroBarEngine(sym) for sym in symbols
        }

    def on_tick(self, symbol: str, price: float, qty: float, side: str, ts: float) -> dict | None:
        """Route tick to the right engine.  Returns closed bar dict or None."""
        eng = self._engines.get(symbol)
        if eng:
            return eng.on_tick(price, qty, side, ts)
        return None

    def last_bar(self, symbol: str) -> dict | None:
        eng = self._engines.get(symbol)
        return eng.last_bar() if eng else None

    def bars(self, symbol: str) -> list[dict]:
        eng = self._engines.get(symbol)
        return eng.bars() if eng else []

    def n_bars(self, symbol: str) -> int:
        eng = self._engines.get(symbol)
        return eng.n_bars() if eng else 0
