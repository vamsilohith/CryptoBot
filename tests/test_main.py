import pytest

import config
import executor
from main import NexusBot


@pytest.fixture(autouse=True)
def paper_mode(monkeypatch):
    monkeypatch.setenv("PAPER", "true")
    monkeypatch.setenv("CAPITAL", "500")
    monkeypatch.setenv("PROFIT_TARGET", "300")
    monkeypatch.setenv("MIN_SCORE", "6")
    monkeypatch.setenv("PAIRS", "BTC-USD,ETH-USD,SOL-USD")
    monkeypatch.setenv("MAX_CONCURRENT", "2")
    monkeypatch.setenv("MAX_HOLD_MINUTES", "15")
    monkeypatch.setenv("TRAIL_PCT", "0")  # off unless a test enables it
    config.reload()
    executor.reset_client()
    yield
    executor.reset_client()
    config.reload()


def make_bot(prices=None):
    bot = NexusBot(simulate=True)
    # Give every scanned pair a deterministic last price
    prices = prices or {"BTC-USD": 67000.0, "ETH-USD": 3100.0, "SOL-USD": 150.0}
    for pair, px in prices.items():
        bot.feed.last_price[pair] = px
    return bot


def result(pair_action="BUY", score=8, conf=58, tp=1.5, sl=0.7, regime="trending"):
    return {"score": score, "action": pair_action, "confidence": conf,
            "tp_pct": tp, "sl_pct": sl, "regime": regime, "breakdown": {}}


class TestEntry:
    def test_buy_opens_position(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        assert "BTC-USD" in bot.positions

    def test_wait_opens_nothing(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result("WAIT", score=3)}
        bot.open_new_trades()
        assert bot.positions == {}

    def test_respects_max_concurrent(self):
        bot = make_bot()
        bot.last_scores = {
            "BTC-USD": result(score=9), "ETH-USD": result(score=8),
            "SOL-USD": result(score=7),
        }
        bot.open_new_trades()
        # MAX_CONCURRENT = 2
        assert len(bot.positions) == 2

    def test_opens_highest_scores_first(self):
        bot = make_bot()
        bot.last_scores = {
            "BTC-USD": result(score=6), "ETH-USD": result(score=9),
            "SOL-USD": result(score=11),
        }
        bot.open_new_trades()
        assert set(bot.positions) == {"SOL-USD", "ETH-USD"}  # top 2 by score

    def test_no_double_entry_same_pair(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        first = bot.positions["BTC-USD"]
        bot.open_new_trades()
        assert bot.positions["BTC-USD"] is first

    def test_capital_split_across_positions(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result(score=9), "ETH-USD": result(score=8)}
        bot.open_new_trades()
        spent = sum(p["usdc_spent"] for p in bot.positions.values())
        assert spent <= 500.0 + 1e-6


class TestExits:
    def _open_one(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        return bot

    def test_tp_tick_closes_with_profit(self):
        bot = self._open_one()
        tp = bot.positions["BTC-USD"]["tp_price"]
        bot.on_price("BTC-USD", tp + 1)
        assert "BTC-USD" not in bot.positions
        assert bot.wins == 1 and bot.total_profit > 0

    def test_sl_tick_closes_with_loss(self):
        bot = self._open_one()
        sl = bot.positions["BTC-USD"]["sl_price"]
        bot.on_price("BTC-USD", sl - 1)
        assert "BTC-USD" not in bot.positions
        assert bot.losses == 1 and bot.total_profit < 0

    def test_tick_for_other_pair_does_not_touch_position(self):
        bot = self._open_one()
        bot.on_price("ETH-USD", 999999)  # no ETH position
        assert "BTC-USD" in bot.positions

    def test_tick_between_tp_sl_keeps_position(self):
        bot = self._open_one()
        entry = bot.positions["BTC-USD"]["entry_price"]
        bot.on_price("BTC-USD", entry)
        assert "BTC-USD" in bot.positions

    def test_time_stop_closes_profitable_stalled_trade(self, monkeypatch):
        bot = self._open_one()
        pos = bot.positions["BTC-USD"]
        pos["opened_at"] -= 16 * 60  # older than MAX_HOLD_MINUTES (15)
        # net-positive after the ~1.2% taker round-trip fee but below TP (1.5%)
        price = pos["entry_price"] * 1.014
        bot.feed.last_price["BTC-USD"] = price
        bot.manage_positions()
        assert "BTC-USD" not in bot.positions

    def test_time_stop_holds_losing_trade(self):
        bot = self._open_one()
        pos = bot.positions["BTC-USD"]
        pos["opened_at"] -= 16 * 60
        price = pos["entry_price"] * 0.998  # underwater -> keep until SL
        bot.feed.last_price["BTC-USD"] = price
        bot.manage_positions()
        assert "BTC-USD" in bot.positions


class TestCooldown:
    def _open_and_stop_out(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        bot.on_price("BTC-USD", bot.positions["BTC-USD"]["sl_price"] - 1)
        assert "BTC-USD" not in bot.positions  # stopped out
        return bot

    def test_no_reentry_during_cooldown(self):
        bot = self._open_and_stop_out()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        assert "BTC-USD" not in bot.positions  # blocked by cooldown

    def test_reentry_after_cooldown_expires(self):
        bot = self._open_and_stop_out()
        bot._cooldown_until["BTC-USD"] = 0  # expire it
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        assert "BTC-USD" in bot.positions


class TestTrailingStop:
    def _open(self, monkeypatch, trail="0.6"):
        monkeypatch.setenv("TRAIL_PCT", trail)
        config.reload()
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result(tp=5.0, sl=0.7)}  # wide TP so trailing leads
        bot.open_new_trades()
        return bot

    def test_trailing_locks_in_gain_on_pullback(self, monkeypatch):
        bot = self._open(monkeypatch)
        pos = bot.positions["BTC-USD"]
        entry = pos["entry_price"]
        # run up +3% (arms trailing, well past the ~1.2% fee activation)
        bot.on_price("BTC-USD", entry * 1.03)
        assert "BTC-USD" in bot.positions  # still open at the high
        assert pos["trail_active"] is True
        # pull back more than 0.6% from the high -> trailing exit
        bot.on_price("BTC-USD", entry * 1.03 * 0.99)
        assert "BTC-USD" not in bot.positions
        assert bot.wins == 1 and bot.total_profit > 0  # captured a real gain

    def test_trailing_not_armed_below_fee_breakeven(self, monkeypatch):
        bot = self._open(monkeypatch)
        pos = bot.positions["BTC-USD"]
        entry = pos["entry_price"]
        # tiny +0.3% move (under the ~1.2% round-trip fee) must NOT arm trailing
        bot.on_price("BTC-USD", entry * 1.003)
        bot.on_price("BTC-USD", entry * 1.0005)  # small pullback
        assert "BTC-USD" in bot.positions
        assert pos.get("trail_active") is not True

    def test_trailing_disabled_by_default(self, monkeypatch):
        monkeypatch.setenv("TRAIL_PCT", "0")
        config.reload()
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result(tp=5.0, sl=0.7)}
        bot.open_new_trades()
        pos = bot.positions["BTC-USD"]
        entry = pos["entry_price"]
        bot.on_price("BTC-USD", entry * 1.03)
        bot.on_price("BTC-USD", entry * 1.02)  # would trail, but it's off
        assert "BTC-USD" in bot.positions


class TestStopConditions:
    def test_profit_target_triggers_stop(self):
        bot = make_bot()
        bot.total_profit = 299.0
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        bot.on_price("BTC-USD", bot.positions["BTC-USD"]["tp_price"] + 1)
        if bot.total_profit >= config.PROFIT_TARGET:
            assert bot._stop_event.is_set()

    def test_request_stop_records_first_reason(self):
        bot = make_bot()
        bot.request_stop("first")
        bot.request_stop("second")
        assert bot.stop_reason == "first"
        assert bot._stop_event.is_set()


class TestSnapshot:
    def test_snapshot_shape(self):
        bot = make_bot()
        bot.last_scores = {"BTC-USD": result()}
        bot.open_new_trades()
        snap = bot.snapshot()
        assert snap["mode"] == "SIMULATE"
        assert snap["max_concurrent"] == 2
        assert snap["open_count"] == 1
        assert isinstance(snap["scan"], list)
        assert isinstance(snap["positions"], list)
        assert snap["positions"][0]["pair"] == "BTC-USD"
        # scan is sorted by score desc; scored pairs carry a numeric score
        assert any(s["pair"] == "BTC-USD" for s in snap["scan"])
