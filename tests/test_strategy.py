import pytest

import config
import strategy


@pytest.fixture(autouse=True)
def restore_config():
    yield
    config.reload()


def test_net_pnl_is_pure_fee_when_flat(monkeypatch):
    monkeypatch.setenv("ORDER_TYPE", "taker")
    monkeypatch.setenv("FEE_REBATE_PCT", "0")
    config.reload()
    pnl = strategy.net_pnl(100.0, 1.0, 100.0)  # no price move
    assert pnl == pytest.approx(-(100.0 + 100.0) * config.EFFECTIVE_FEE_PCT / 100.0)
    assert pnl < 0


def test_trailing_off_by_default(monkeypatch):
    monkeypatch.setenv("TRAIL_PCT", "0")
    config.reload()
    pos = {"entry_price": 100.0}
    strategy.init_trailing(pos)
    assert strategy.trailing_hit(pos, 110.0) is False


def test_trailing_arms_past_fee_then_hits_on_pullback(monkeypatch):
    monkeypatch.setenv("TRAIL_PCT", "0.6")
    monkeypatch.setenv("ORDER_TYPE", "taker")
    config.reload()
    pos = {"entry_price": 100.0}
    strategy.init_trailing(pos)
    # +3% high arms trailing but we're at the high (not below the stop)
    assert strategy.trailing_hit(pos, 103.0) is False
    assert pos["trail_active"] is True
    # pull back >0.6% from the 103 high -> trailing exit
    assert strategy.trailing_hit(pos, 103.0 * 0.99) is True


def test_trailing_not_armed_below_fee_breakeven(monkeypatch):
    monkeypatch.setenv("TRAIL_PCT", "0.6")
    monkeypatch.setenv("ORDER_TYPE", "taker")
    config.reload()
    pos = {"entry_price": 100.0}
    strategy.init_trailing(pos)
    strategy.trailing_hit(pos, 100.3)  # +0.3% < ~1.2% fee
    assert pos.get("trail_active") is not True


def test_price_exit_reason_order(monkeypatch):
    monkeypatch.setenv("TRAIL_PCT", "0")
    config.reload()
    pos = {"entry_price": 100.0, "tp_price": 101.5, "sl_price": 99.3}
    strategy.init_trailing(pos)
    assert strategy.price_exit_reason(pos, 101.6) == "TP"
    assert strategy.price_exit_reason(pos, 99.2) == "SL"
    assert strategy.price_exit_reason(pos, 100.0) is None
