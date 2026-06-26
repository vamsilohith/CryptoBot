"""Signal scorer for the NEXUS SCALPER bot — fee-adjusted for Coinbase.

Combines six indicators into a 0-11 score and derives fee-adjusted
take-profit / stop-loss targets. Coinbase round-trip maker fees are
~0.8%, so ranging (flat) markets are skipped entirely and TP minimums
are 1.5%+ so every win clears fees.
"""

import config
from indicators import (
    calc_atr,
    calc_bollinger,
    calc_ema,
    calc_macd,
    calc_momentum,
    calc_rsi,
    calc_stoch_rsi,
)

# Regime thresholds now live in config (tunable via the dashboard's
# "Sensitivity" control); see config.REGIME_* and detect_regime below.


def _score_rsi(rsi):
    if rsi < 30:
        return 2
    if rsi < 42:
        return 1
    if rsi > 72:
        return -2
    if rsi > 60:
        return -1
    return 0


def _score_macd(macd_line, histogram):
    if histogram > 0 and macd_line > 0:
        return 2
    if histogram > 0:
        return 1
    if histogram < 0 and macd_line < 0:
        return -2
    return -1


def _score_ema(ema5, ema9, ema21):
    if ema5 > ema9 > ema21:
        return 2
    if ema5 > ema21:
        return 1
    if ema5 < ema9 < ema21:
        return -2
    return -1


def _score_bollinger(position):
    if position < 0.1:
        return 2
    if position < 0.25:
        return 1
    if position > 0.9:
        return -2
    if position > 0.75:
        return -1
    return 0


def _score_stoch_rsi(stoch):
    if stoch < 20:
        return 2
    if stoch < 35:
        return 1
    if stoch > 80:
        return -2
    if stoch > 65:
        return -1
    return 0


def _score_momentum(momentum):
    if momentum > 0.15:
        return 1
    if momentum < -0.15:
        return -1
    return 0


def detect_regime(atr_pct, ema_spread_pct):
    """Classify market regime from volatility and trend strength.

    Thresholds come from config so the dashboard can tune how readily the bot
    treats a move as tradable.
    """
    if atr_pct >= config.REGIME_VOLATILE_ATR:
        return "volatile"
    if atr_pct >= config.REGIME_TRENDING_ATR or \
            ema_spread_pct >= config.REGIME_TRENDING_EMA:
        return "trending"
    return "ranging"


def targets_for_regime(regime, atr_pct):
    """Fee-adjusted TP/SL percentages for the regime. Ranging returns (0, 0)."""
    if regime == "trending":
        return max(1.5, atr_pct * 2.0), max(0.7, atr_pct * 0.9)
    if regime == "volatile":
        return max(2.0, atr_pct * 2.5), max(1.0, atr_pct * 1.2)
    return 0.0, 0.0


def score(prices, min_score=None):
    """Score the price series and decide BUY or WAIT.

    Returns a dict: score (0-11), action (BUY/WAIT), confidence (0-100),
    tp_pct, sl_pct, regime, breakdown.
    """
    if min_score is None:
        min_score = config.MIN_SCORE

    last = prices[-1]
    rsi = calc_rsi(prices)
    macd_line, histogram = calc_macd(prices)
    ema5 = calc_ema(prices, 5)
    ema9 = calc_ema(prices, 9)
    ema21 = calc_ema(prices, 21)
    _, _, bb_position = calc_bollinger(prices)
    stoch = calc_stoch_rsi(prices)
    momentum = calc_momentum(prices)
    atr = calc_atr(prices)

    atr_pct = (atr / last * 100.0) if last else 0.0
    ema_spread_pct = (abs(ema5 - ema21) / last * 100.0) if last else 0.0

    breakdown = {
        "rsi": _score_rsi(rsi),
        "macd": _score_macd(macd_line, histogram),
        "ema": _score_ema(ema5, ema9, ema21),
        "bollinger": _score_bollinger(bb_position),
        "stoch_rsi": _score_stoch_rsi(stoch),
        "momentum": _score_momentum(momentum),
    }
    raw_score = sum(breakdown.values())
    score_value = max(0, min(11, raw_score))

    regime = detect_regime(atr_pct, ema_spread_pct)
    tp_pct, sl_pct = targets_for_regime(regime, atr_pct)

    confidence = min(97, max(0, 50 + raw_score))
    action = "BUY" if score_value >= min_score and regime != "ranging" else "WAIT"

    return {
        "score": score_value,
        "action": action,
        "confidence": confidence,
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "regime": regime,
        "breakdown": breakdown,
        "atr_pct": atr_pct,
        "indicators": {
            "rsi": rsi,
            "macd_line": macd_line,
            "macd_histogram": histogram,
            "ema5": ema5,
            "ema9": ema9,
            "ema21": ema21,
            "bb_position": bb_position,
            "stoch_rsi": stoch,
            "momentum": momentum,
        },
    }


if __name__ == "__main__":
    import random

    random.seed(7)
    price = 67000.0
    prices = []
    for _ in range(100):
        price *= 1 + random.gauss(0.0005, 0.004)
        prices.append(price)
    result = score(prices)
    print(f"Score:      {result['score']}/11")
    print(f"Action:     {result['action']}")
    print(f"Regime:     {result['regime']} (ATR {result['atr_pct']:.2f}%)")
    print(f"Confidence: {result['confidence']}%")
    print(f"TP/SL:      {result['tp_pct']:.2f}% / {result['sl_pct']:.2f}%")
    print(f"Breakdown:  {result['breakdown']}")
