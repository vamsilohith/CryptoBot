"""Tests for solana_bot/indicators.py — identical logic to the Coinbase bot."""
import pytest
from indicators import (
    calc_atr, calc_bollinger, calc_ema, calc_macd,
    calc_momentum, calc_rsi, calc_stoch_rsi,
)

# A perfectly linear series makes MACD histogram = 0 and StochRSI = 50
# because fast/slow EMAs track identically. Use exponential/curved series so
# the indicators have real signal to detect.
UP   = [100 * (1.005 ** i) for i in range(100)]   # compounding +0.5%/bar
DOWN = [200 * (0.995 ** i) for i in range(100)]   # compounding -0.5%/bar
FLAT = [100.0] * 100


# ── RSI ─────────────────────────────────────────────────────────────────────

def test_rsi_uptrend_high():
    assert calc_rsi(UP) > 60

def test_rsi_downtrend_low():
    assert calc_rsi(DOWN) < 40

def test_rsi_flat_neutral():
    assert abs(calc_rsi(FLAT) - 50.0) < 5

def test_rsi_insufficient_data_returns_50():
    assert calc_rsi([100, 101], period=14) == 50.0


# ── EMA ─────────────────────────────────────────────────────────────────────

def test_ema_uptrend_above_average():
    avg = sum(UP) / len(UP)
    assert calc_ema(UP, 9) > avg

def test_ema_short_series_fallback():
    assert calc_ema([100.0], 9) == pytest.approx(100.0)

def test_ema_empty_returns_zero():
    assert calc_ema([], 9) == 0.0


# ── MACD ────────────────────────────────────────────────────────────────────

def test_macd_uptrend_positive_histogram():
    _, hist = calc_macd(UP)
    assert hist > 0

def test_macd_downtrend_negative_line():
    # The MACD LINE (fast - slow EMA) is the reliable directional signal in a
    # downtrend; the histogram measures momentum change and can briefly be
    # positive even while price is falling if the descent is decelerating.
    macd_line, _ = calc_macd(DOWN)
    assert macd_line < 0

def test_macd_insufficient_data_zeros():
    assert calc_macd([100.0] * 5) == (0.0, 0.0)


# ── Bollinger ────────────────────────────────────────────────────────────────

def test_bollinger_upper_above_lower():
    upper, lower, _ = calc_bollinger(UP)
    assert upper > lower

def test_bollinger_position_uptrend_high():
    _, _, pos = calc_bollinger(UP)
    assert pos > 0.5

def test_bollinger_position_downtrend_low():
    _, _, pos = calc_bollinger(DOWN)
    assert pos < 0.5

def test_bollinger_empty_neutral():
    assert calc_bollinger([]) == (0.0, 0.0, 0.5)


# ── StochRSI ─────────────────────────────────────────────────────────────────

def test_stoch_rsi_uptrend_high():
    # StochRSI needs RSI variability across its rolling window; a perfectly
    # smooth exponential gives RSI=100 every bar → hi==lo → 50. Use a series
    # with retracements so different bars produce different RSI values.
    import random; random.seed(99)
    noisy_up = [100.0]
    for _ in range(99):
        noisy_up.append(noisy_up[-1] * (1 + 0.004 + random.gauss(0, 0.003)))
    assert calc_stoch_rsi(noisy_up) > 50

def test_stoch_rsi_downtrend_low():
    # StochRSI < 50 requires the RSI to be DECLINING within its 14-bar window.
    # Long uptrend (high RSI) then a sudden short crash (low RSI) ensures the
    # 14-bar RSI window spans both phases → current RSI sits at the bottom.
    crash_after_uptrend = [100 + i * 0.5 for i in range(60)] + [130 - i * 5 for i in range(10)]
    val = calc_stoch_rsi(crash_after_uptrend)
    assert val < 50, f"Expected StochRSI < 50 after crash, got {val}"

def test_stoch_rsi_insufficient_returns_50():
    assert calc_stoch_rsi([100.0] * 5) == 50.0


# ── ATR ──────────────────────────────────────────────────────────────────────

def test_atr_volatile_series():
    import random; random.seed(42)
    vol = [100 + random.gauss(0, 2) for _ in range(30)]
    assert calc_atr(vol) > 0

def test_atr_flat_near_zero():
    assert calc_atr(FLAT) == pytest.approx(0.0)

def test_atr_insufficient_returns_zero():
    assert calc_atr([100.0] * 3) == 0.0


# ── Momentum ─────────────────────────────────────────────────────────────────

def test_momentum_uptrend_positive():
    assert calc_momentum(UP) > 0

def test_momentum_downtrend_negative():
    assert calc_momentum(DOWN) < 0

def test_momentum_flat_zero():
    assert calc_momentum(FLAT) == pytest.approx(0.0)
