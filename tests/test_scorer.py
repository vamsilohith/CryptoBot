import config
import scorer


def make_oversold_trending(n=100, start=67000.0):
    """Steady decline then a sharp turn up: oversold + fresh upward momentum."""
    prices = []
    price = start
    for i in range(n - 8):
        price *= 0.998  # steady sell-off -> RSI low, price at lower band
        prices.append(price)
    for i in range(8):
        price *= 1.004  # sharp reversal -> positive momentum
        prices.append(price)
    return prices


def make_overbought(n=100, start=67000.0):
    prices = []
    price = start
    for _ in range(n):
        price *= 1.003
        prices.append(price)
    return prices


def make_flat(n=100, level=67000.0):
    # tiny oscillation: ranging regime
    return [level + (1 if i % 2 else -1) * 0.5 for i in range(n)]


class TestScoreOutput:
    def test_keys_present(self):
        result = scorer.score(make_flat())
        for key in ("score", "action", "confidence", "tp_pct", "sl_pct",
                    "regime", "breakdown"):
            assert key in result

    def test_score_bounds(self):
        for series in (make_oversold_trending(), make_overbought(), make_flat()):
            result = scorer.score(series)
            assert 0 <= result["score"] <= 11
            assert 0 <= result["confidence"] <= 100
            assert result["action"] in ("BUY", "WAIT")

    def test_breakdown_has_all_six_signals(self):
        breakdown = scorer.score(make_flat())["breakdown"]
        assert set(breakdown) == {"rsi", "macd", "ema", "bollinger",
                                  "stoch_rsi", "momentum"}


class TestRegime:
    def test_flat_market_is_ranging(self):
        assert scorer.score(make_flat())["regime"] == "ranging"

    def test_detect_regime_thresholds(self):
        assert scorer.detect_regime(1.0, 0.0) == "volatile"
        assert scorer.detect_regime(0.5, 0.0) == "trending"
        assert scorer.detect_regime(0.1, 0.5) == "trending"  # strong EMA spread
        assert scorer.detect_regime(0.1, 0.01) == "ranging"

    def test_detect_regime_respects_config(self, monkeypatch):
        # Aggressive sensitivity: smaller moves count as tradable
        monkeypatch.setattr(config, "REGIME_VOLATILE_ATR", 0.25)
        monkeypatch.setattr(config, "REGIME_TRENDING_ATR", 0.12)
        monkeypatch.setattr(config, "REGIME_TRENDING_EMA", 0.06)
        assert scorer.detect_regime(0.30, 0.0) == "volatile"
        assert scorer.detect_regime(0.15, 0.0) == "trending"
        assert scorer.detect_regime(0.05, 0.02) == "ranging"


class TestActions:
    def test_ranging_market_never_buys(self):
        result = scorer.score(make_flat(), min_score=0)
        assert result["action"] == "WAIT"
        assert result["tp_pct"] == 0.0 and result["sl_pct"] == 0.0

    def test_overbought_market_waits(self):
        result = scorer.score(make_overbought(), min_score=6)
        assert result["action"] == "WAIT"

    def test_buy_when_all_signals_align(self, monkeypatch):
        # Force every indicator into its bullish zone, then verify the
        # decision logic fires a BUY.
        monkeypatch.setattr(scorer, "calc_rsi", lambda p, period=14: 25.0)
        monkeypatch.setattr(scorer, "calc_macd", lambda p: (5.0, 2.0))
        monkeypatch.setattr(
            scorer, "calc_ema",
            lambda p, period: {5: 102.0, 9: 101.0, 21: 100.0}[period],
        )
        monkeypatch.setattr(
            scorer, "calc_bollinger", lambda p: (110.0, 90.0, 0.05)
        )
        monkeypatch.setattr(scorer, "calc_stoch_rsi", lambda p, period=14: 10.0)
        monkeypatch.setattr(scorer, "calc_momentum", lambda p, lookback=5: 0.5)
        monkeypatch.setattr(scorer, "calc_atr", lambda p, period=14: 0.5)

        result = scorer.score([100.0] * 50, min_score=6)
        assert result["score"] == 11
        assert result["regime"] == "trending"  # ATR 0.5% on price 100
        assert result["action"] == "BUY"
        assert result["tp_pct"] >= 1.5 and result["sl_pct"] >= 0.7
        assert result["confidence"] == 61  # 50 + raw score 11

    def test_min_score_gate(self):
        prices = make_oversold_trending()
        result = scorer.score(prices, min_score=99)
        assert result["action"] == "WAIT"


class TestSignalScorers:
    def test_rsi_thresholds(self):
        assert scorer._score_rsi(25) == 2
        assert scorer._score_rsi(35) == 1
        assert scorer._score_rsi(50) == 0
        assert scorer._score_rsi(65) == -1
        assert scorer._score_rsi(80) == -2

    def test_macd_thresholds(self):
        assert scorer._score_macd(1.0, 1.0) == 2
        assert scorer._score_macd(-1.0, 1.0) == 1
        assert scorer._score_macd(-1.0, -1.0) == -2
        assert scorer._score_macd(1.0, -1.0) == -1

    def test_ema_thresholds(self):
        assert scorer._score_ema(102, 101, 100) == 2
        assert scorer._score_ema(102, 99, 100) == 1
        assert scorer._score_ema(100, 101, 102) == -2
        assert scorer._score_ema(100, 102, 101) == -1

    def test_bollinger_thresholds(self):
        assert scorer._score_bollinger(0.05) == 2
        assert scorer._score_bollinger(0.20) == 1
        assert scorer._score_bollinger(0.50) == 0
        assert scorer._score_bollinger(0.80) == -1
        assert scorer._score_bollinger(0.95) == -2

    def test_stoch_rsi_thresholds(self):
        assert scorer._score_stoch_rsi(10) == 2
        assert scorer._score_stoch_rsi(30) == 1
        assert scorer._score_stoch_rsi(50) == 0
        assert scorer._score_stoch_rsi(70) == -1
        assert scorer._score_stoch_rsi(90) == -2

    def test_momentum_thresholds(self):
        assert scorer._score_momentum(0.5) == 1
        assert scorer._score_momentum(0.0) == 0
        assert scorer._score_momentum(-0.5) == -1


class TestFeeAdjustedTargets:
    def test_trending_minimums(self):
        tp, sl = scorer.targets_for_regime("trending", atr_pct=0.1)
        assert tp == 1.5 and sl == 0.7

    def test_trending_scales_with_atr(self):
        tp, sl = scorer.targets_for_regime("trending", atr_pct=1.0)
        assert tp == 2.0 and sl == 0.9

    def test_volatile_minimums(self):
        tp, sl = scorer.targets_for_regime("volatile", atr_pct=0.1)
        assert tp == 2.0 and sl == 1.0

    def test_volatile_scales_with_atr(self):
        tp, sl = scorer.targets_for_regime("volatile", atr_pct=1.2)
        assert tp == 3.0 and abs(sl - 1.44) < 1e-9

    def test_ranging_skips(self):
        assert scorer.targets_for_regime("ranging", atr_pct=0.3) == (0.0, 0.0)

    def test_tp_always_clears_round_trip_fees(self):
        # 0.8% round trip: every tradable regime's minimum TP must exceed it
        for regime in ("trending", "volatile"):
            tp, _ = scorer.targets_for_regime(regime, atr_pct=0.01)
            assert tp > 0.8
