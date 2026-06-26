import math

import indicators


UP = [100 + i * 0.5 for i in range(60)]
DOWN = [130 - i * 0.5 for i in range(60)]
FLAT = [100.0] * 60


class TestRSI:
    def test_all_gains_is_100(self):
        assert indicators.calc_rsi(UP) == 100.0

    def test_all_losses_is_0(self):
        assert indicators.calc_rsi(DOWN) == 0.0

    def test_flat_is_neutral(self):
        assert indicators.calc_rsi(FLAT) == 50.0

    def test_insufficient_data_returns_neutral(self):
        assert indicators.calc_rsi([100.0, 101.0]) == 50.0

    def test_bounded(self):
        mixed = [100 + math.sin(i / 3) * 5 for i in range(60)]
        rsi = indicators.calc_rsi(mixed)
        assert 0.0 <= rsi <= 100.0


class TestEMA:
    def test_constant_series(self):
        assert indicators.calc_ema(FLAT, 9) == 100.0

    def test_tracks_recent_prices(self):
        # EMA of an uptrend sits below the latest price but above the mean
        ema = indicators.calc_ema(UP, 9)
        assert sum(UP) / len(UP) < ema < UP[-1]

    def test_short_series_falls_back_to_average(self):
        assert indicators.calc_ema([10.0, 20.0], 9) == 15.0

    def test_empty(self):
        assert indicators.calc_ema([], 9) == 0.0

    def test_faster_ema_closer_to_price(self):
        ema5 = indicators.calc_ema(UP, 5)
        ema21 = indicators.calc_ema(UP, 21)
        assert ema5 > ema21  # uptrend: fast EMA above slow


class TestMACD:
    def test_uptrend_positive(self):
        line, hist = indicators.calc_macd(UP)
        assert line > 0

    def test_downtrend_negative(self):
        line, hist = indicators.calc_macd(DOWN)
        assert line < 0

    def test_flat_zero(self):
        line, hist = indicators.calc_macd(FLAT)
        assert line == 0.0 and hist == 0.0

    def test_insufficient_data(self):
        assert indicators.calc_macd([1.0] * 10) == (0.0, 0.0)


class TestBollinger:
    def test_flat_bands_neutral_position(self):
        upper, lower, pos = indicators.calc_bollinger(FLAT)
        assert upper == lower == 100.0
        assert pos == 0.5

    def test_uptrend_price_near_upper_band(self):
        upper, lower, pos = indicators.calc_bollinger(UP)
        assert upper > lower
        assert pos > 0.75

    def test_downtrend_price_near_lower_band(self):
        _, _, pos = indicators.calc_bollinger(DOWN)
        assert pos < 0.25

    def test_position_clamped(self):
        _, _, pos = indicators.calc_bollinger(UP)
        assert 0.0 <= pos <= 1.0

    def test_insufficient_data(self):
        upper, lower, pos = indicators.calc_bollinger([100.0] * 5)
        assert pos == 0.5


class TestStochRSI:
    def test_bounded(self):
        mixed = [100 + math.sin(i / 4) * 3 for i in range(80)]
        val = indicators.calc_stoch_rsi(mixed)
        assert 0.0 <= val <= 100.0

    def test_insufficient_data_neutral(self):
        assert indicators.calc_stoch_rsi([100.0] * 10) == 50.0

    def test_flat_neutral(self):
        assert indicators.calc_stoch_rsi(FLAT) == 50.0


class TestATR:
    def test_constant_step(self):
        # every close-to-close move is exactly 0.5
        assert abs(indicators.calc_atr(UP) - 0.5) < 1e-9

    def test_flat_is_zero(self):
        assert indicators.calc_atr(FLAT) == 0.0

    def test_insufficient_data(self):
        assert indicators.calc_atr([100.0] * 5) == 0.0


class TestMomentum:
    def test_uptrend_positive(self):
        assert indicators.calc_momentum(UP) > 0

    def test_downtrend_negative(self):
        assert indicators.calc_momentum(DOWN) < 0

    def test_exact_value(self):
        prices = [100.0] * 10 + [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        # 5 bars back was 100, now 105 -> +5%
        assert abs(indicators.calc_momentum(prices, lookback=5) - 5.0) < 1e-9

    def test_insufficient_data(self):
        assert indicators.calc_momentum([100.0, 101.0]) == 0.0
