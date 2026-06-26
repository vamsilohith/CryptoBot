import pytest

import backtest
import config
import scorer


@pytest.fixture(autouse=True)
def deterministic(monkeypatch):
    # zero slippage + no cooldown so trade math is exact and re-entries allowed
    monkeypatch.setenv("ORDER_TYPE", "taker")
    monkeypatch.setenv("FEE_REBATE_PCT", "0")
    monkeypatch.setenv("SLIPPAGE_PCT", "0")
    monkeypatch.setenv("COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("TRAIL_PCT", "0")
    monkeypatch.setenv("MAX_HOLD_MINUTES", "15")
    config.reload()
    yield
    config.reload()


def _c(ts, o, h, l, cl):
    return {"start": ts * 60, "open": o, "high": h, "low": l, "close": cl}


def _flat_warmup(n=30, price=100.0):
    return [_c(i, price, price, price, price) for i in range(n)]


def _force_buy(monkeypatch, tp=2.0, sl=1.0):
    monkeypatch.setattr(scorer, "score",
                        lambda w: {"action": "BUY", "tp_pct": tp, "sl_pct": sl})


def test_unit_slip_direction():
    config.reload()
    # default slippage 0 in this fixture
    assert backtest._slip(100.0, "buy") == 100.0
    assert backtest._slip(100.0, "sell") == 100.0


def test_tp_exit_is_profitable(monkeypatch):
    _force_buy(monkeypatch, tp=2.0, sl=1.0)
    candles = _flat_warmup()                      # entry at the 30th candle @100
    candles.append(_c(30, 100, 100.5, 100, 100))  # nothing
    candles.append(_c(31, 100, 103, 100, 101))    # high 103 >= tp(102) -> TP
    trades = backtest.backtest_pair("BTC-USD", candles, 100.0)
    assert trades and trades[-1]["reason"] == "TP"
    assert trades[-1]["pnl"] > 0                   # 2% gross beats 1.2% fee


def test_sl_exit_is_a_loss(monkeypatch):
    _force_buy(monkeypatch, tp=2.0, sl=1.0)
    candles = _flat_warmup()
    candles.append(_c(30, 100, 100, 98.5, 99))     # low 98.5 <= sl(99) -> SL
    trades = backtest.backtest_pair("BTC-USD", candles, 100.0)
    assert trades and trades[-1]["reason"] == "SL"
    assert trades[-1]["pnl"] < 0


def test_sl_assumed_first_when_candle_spans_both(monkeypatch):
    _force_buy(monkeypatch, tp=2.0, sl=1.0)
    candles = _flat_warmup()
    # one candle reaches BOTH tp(102) and sl(99) -> conservative SL
    candles.append(_c(30, 100, 103, 98, 100))
    trades = backtest.backtest_pair("BTC-USD", candles, 100.0)
    assert trades and trades[-1]["reason"] == "SL"


def test_time_stop_exits_when_net_green(monkeypatch):
    _force_buy(monkeypatch, tp=5.0, sl=2.0)        # wide TP so time-stop leads
    candles = _flat_warmup()
    # hold >15 min at a price net-positive after the 1.2% fee (+1.5%), below TP
    for i in range(30, 50):
        candles.append(_c(i, 101.5, 101.6, 101.4, 101.5))
    trades = backtest.backtest_pair("BTC-USD", candles, 100.0)
    assert trades and trades[-1]["reason"] == "TIME"
    assert trades[-1]["pnl"] > 0


def test_no_trades_when_signal_waits(monkeypatch):
    monkeypatch.setattr(scorer, "score", lambda w: {"action": "WAIT",
                                                    "tp_pct": 0.0, "sl_pct": 0.0})
    candles = _flat_warmup(60)
    assert backtest.backtest_pair("BTC-USD", candles, 100.0) == []
