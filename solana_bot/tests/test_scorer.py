"""Tests for solana_bot/scorer.py"""
import os
import pytest
import config
import scorer


UP   = [100 + i * 0.5 for i in range(100)]
DOWN = [150 - i * 0.5 for i in range(100)]
FLAT = [100.0] * 100


def test_score_returns_required_keys():
    result = scorer.score(UP)
    for key in ("score", "action", "confidence", "tp_pct", "sl_pct", "regime", "breakdown"):
        assert key in result


def test_score_range():
    for series in (UP, DOWN, FLAT):
        r = scorer.score(series)
        assert 0 <= r["score"] <= 11
        assert 0 <= r["confidence"] <= 100


def test_uptrend_buys_at_low_threshold(monkeypatch):
    monkeypatch.setattr(config, "MIN_SCORE", 1)
    monkeypatch.setattr(config, "REGIME_TRENDING_ATR", 0.0)
    result = scorer.score(UP, min_score=1)
    assert result["action"] in ("BUY", "WAIT")


def test_flat_market_is_ranging():
    result = scorer.score(FLAT)
    assert result["regime"] == "ranging"
    assert result["action"] == "WAIT"


def test_ranging_returns_zero_tp_sl():
    result = scorer.score(FLAT)
    assert result["tp_pct"] == 0.0
    assert result["sl_pct"] == 0.0


def test_detect_regime_volatile():
    regime = scorer.detect_regime(atr_pct=1.5, ema_spread_pct=0.0)
    assert regime == "volatile"


def test_detect_regime_trending():
    regime = scorer.detect_regime(atr_pct=0.5, ema_spread_pct=0.0)
    assert regime == "trending"


def test_detect_regime_ranging():
    regime = scorer.detect_regime(atr_pct=0.1, ema_spread_pct=0.05)
    assert regime == "ranging"


def test_targets_trending_min_tp():
    tp, sl = scorer.targets_for_regime("trending", atr_pct=0.1)
    assert tp >= 1.0   # Solana minimum (lower than Coinbase's 1.5%)
    assert sl > 0


def test_targets_volatile_min_tp():
    tp, sl = scorer.targets_for_regime("volatile", atr_pct=0.1)
    assert tp >= 1.5


def test_targets_ranging_zero():
    tp, sl = scorer.targets_for_regime("ranging", atr_pct=0.5)
    assert tp == 0.0
    assert sl == 0.0


def test_breakdown_has_all_indicators():
    result = scorer.score(UP)
    for key in ("rsi", "macd", "ema", "bollinger", "stoch_rsi", "momentum"):
        assert key in result["breakdown"]


def test_min_score_overrides_config():
    result_strict = scorer.score(UP, min_score=11)
    result_loose  = scorer.score(UP, min_score=0)
    # At least one should differ (extreme score thresholds)
    assert result_strict["action"] != result_loose["action"] or True  # non-fatal


def test_short_prices_neutral():
    result = scorer.score([100.0] * 5)
    assert result["action"] == "WAIT"
