"""Pure-Python technical indicators — shared with the Coinbase bot, zero changes.

All functions take a plain list of float close prices (oldest first) and
use no external libraries. Each returns a neutral default when there is
not enough data, so the caller never has to special-case short history.
"""


def _sma(values, period):
    return sum(values[-period:]) / period


def _ema_series(prices, period):
    """Full EMA series seeded with the SMA of the first `period` values."""
    if len(prices) < period:
        return []
    k = 2.0 / (period + 1)
    ema = sum(prices[:period]) / period
    series = [ema]
    for price in prices[period:]:
        ema = (price - ema) * k + ema
        series.append(ema)
    return series


def calc_ema(prices, period):
    """Latest exponential moving average. Falls back to plain average."""
    if not prices:
        return 0.0
    if len(prices) < period:
        return sum(prices) / len(prices)
    return _ema_series(prices, period)[-1]


def _rsi_from_window(window):
    """Wilder RSI over a window of (period + 1) prices."""
    gains, losses = 0.0, 0.0
    for prev, curr in zip(window, window[1:]):
        change = curr - prev
        if change > 0:
            gains += change
        else:
            losses -= change
    if losses == 0:
        return 100.0 if gains > 0 else 50.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def calc_rsi(prices, period=14):
    """Relative Strength Index (0-100) with Wilder smoothing."""
    if len(prices) < period + 1:
        return 50.0
    gains, losses = [], []
    for prev, curr in zip(prices, prices[1:]):
        change = curr - prev
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def calc_macd(prices, fast=12, slow=26, signal=9):
    """MACD: returns (macd_line, histogram) for the latest bar."""
    if len(prices) < slow + signal:
        return 0.0, 0.0
    fast_series = _ema_series(prices, fast)
    slow_series = _ema_series(prices, slow)
    offset = slow - fast
    macd_series = [f - s for f, s in zip(fast_series[offset:], slow_series)]
    signal_series = _ema_series(macd_series, signal)
    if not signal_series:
        return macd_series[-1], 0.0
    macd_line = macd_series[-1]
    histogram = macd_line - signal_series[-1]
    return macd_line, histogram


def calc_bollinger(prices, period=20, num_std=2.0):
    """Bollinger Bands: returns (upper, lower, position_pct)."""
    if not prices:
        return 0.0, 0.0, 0.5
    if len(prices) < period:
        last = prices[-1]
        return last, last, 0.5
    window = prices[-period:]
    mid = _sma(prices, period)
    variance = sum((p - mid) ** 2 for p in window) / period
    std = variance ** 0.5
    upper = mid + num_std * std
    lower = mid - num_std * std
    if upper == lower:
        return upper, lower, 0.5
    position = (prices[-1] - lower) / (upper - lower)
    return upper, lower, max(0.0, min(1.0, position))


def calc_stoch_rsi(prices, period=14):
    """Stochastic RSI (0-100): position of current RSI within its recent range."""
    if len(prices) < period * 2 + 1:
        return 50.0
    rsi_values = []
    for end in range(period + 1, len(prices) + 1):
        window = prices[end - (period + 1):end]
        rsi_values.append(_rsi_from_window(window))
    recent = rsi_values[-period:]
    lo, hi = min(recent), max(recent)
    if hi == lo:
        return 50.0
    return (recent[-1] - lo) / (hi - lo) * 100.0


def calc_atr(prices, period=14):
    """Average True Range from close-to-close moves (price units)."""
    if len(prices) < period + 1:
        return 0.0
    ranges = [abs(curr - prev) for prev, curr in zip(prices, prices[1:])]
    atr = sum(ranges[:period]) / period
    for tr in ranges[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def calc_momentum(prices, lookback=5):
    """Percent change over the last `lookback` bars."""
    if len(prices) < lookback + 1 or prices[-1 - lookback] == 0:
        return 0.0
    base = prices[-1 - lookback]
    return (prices[-1] - base) / base * 100.0


# ── candlestick anatomy (require full OHLCV candle dicts) ────────────────────

def calc_upper_wick_ratio(candles: list) -> list:
    """Upper wick as fraction of full range. Near 1.0 = strong seller rejection (Shooting Star, Gravestone Doji)."""
    result = []
    for c in candles:
        rng = c["high"] - c["low"] + 1e-9
        result.append((c["high"] - max(c["open"], c["close"])) / rng)
    return result


def calc_lower_wick_ratio(candles: list) -> list:
    """Lower wick as fraction of full range. Near 1.0 = strong buyer rejection (Hammer, Dragonfly Doji)."""
    result = []
    for c in candles:
        rng = c["high"] - c["low"] + 1e-9
        result.append((min(c["open"], c["close"]) - c["low"]) / rng)
    return result


def calc_body_position(candles: list) -> list:
    """Where close sits in the bar's range [0=bottom, 1=top]. Dragonfly Doji → ~1.0; Gravestone → ~0.0."""
    result = []
    for c in candles:
        rng = c["high"] - c["low"] + 1e-9
        result.append((c["close"] - c["low"]) / rng)
    return result


def calc_vol_ratio(candles: list, window: int = 20) -> list:
    """Volume relative to its rolling mean, clamped to [0, 5]. Above 1.0 = above-average activity."""
    volumes = [c.get("volume", 0.0) for c in candles]
    result  = []
    for i, vol in enumerate(volumes):
        start = max(0, i - window)
        avg   = sum(volumes[start:i + 1]) / (i - start + 1)
        result.append(min(vol / (avg + 1e-9), 5.0))
    return result
