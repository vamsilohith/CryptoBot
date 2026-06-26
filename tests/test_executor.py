from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import config
import executor


@pytest.fixture(autouse=True)
def clean_state():
    executor.reset_client()
    yield
    executor.reset_client()
    config.reload()


@pytest.fixture
def paper_mode(monkeypatch):
    monkeypatch.setenv("PAPER", "true")
    monkeypatch.setenv("CAPITAL", "500")
    config.reload()


# -- helpers for building SDK-shaped responses ------------------------------

def _create_ok(order_id):
    return SimpleNamespace(
        success=True,
        success_response=SimpleNamespace(order_id=order_id),
        error_response=None,
    )


def _create_fail(msg="rejected"):
    return SimpleNamespace(
        success=False,
        success_response=None,
        error_response=SimpleNamespace(message=msg),
    )


def _order(status="FILLED", filled_size="0.001", avg="0"):
    return SimpleNamespace(
        order=SimpleNamespace(
            status=status, filled_size=filled_size, average_filled_price=avg
        )
    )


@pytest.fixture
def live_mode(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("SANDBOX", "true")
    config.reload()
    # Keep fill polling fast in tests
    monkeypatch.setattr(executor, "ORDER_FILL_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(executor, "ORDER_POLL_INTERVAL_SECONDS", 0.01)
    client = MagicMock()
    client.limit_order_gtc_buy.return_value = _create_ok("entry-1")
    client.limit_order_gtc_sell.return_value = _create_ok("sell-1")
    client.trigger_bracket_order_gtc_sell.return_value = _create_ok("bracket-1")
    client.get_order.return_value = _order("FILLED", "0.001", "0")
    monkeypatch.setattr(executor, "_get_client", lambda: client)
    return client


class TestRounding:
    def test_rounds_down_to_increment(self):
        assert executor.round_to_increment(0.0123456789, "0.00000001") == 0.01234567

    def test_coarse_increment(self):
        assert executor.round_to_increment(1.999, "0.001") == 1.999
        assert executor.round_to_increment(1.9999, "0.001") == 1.999

    def test_zero_increment_passthrough(self):
        assert executor.round_to_increment(1.5, "0") == 1.5


class TestPaperMode:
    def test_balance_starts_at_capital(self, paper_mode):
        assert executor.get_usdc_balance() == 500.0

    def test_open_trade_returns_position(self, paper_mode):
        pos = executor.open_trade("BTC-USD", 100.0, tp_pct=1.5, sl_pct=0.7,
                                  market_price=67000.0)
        assert pos is not None
        assert pos["entry_price"] == pytest.approx(67000 * 1.0001, rel=1e-6)
        assert pos["tp_price"] == pytest.approx(pos["entry_price"] * 1.015)
        assert pos["sl_price"] == pytest.approx(pos["entry_price"] * 0.993)
        assert pos["base_size"] > 0
        assert pos["order_id"].startswith("nexus_buy_")
        assert pos["bracket_order_id"] is None

    def test_open_trade_debits_balance(self, paper_mode):
        executor.open_trade("BTC-USD", 100.0, 1.5, 0.7, market_price=67000.0)
        assert executor.get_usdc_balance() < 500.0 - 99.0  # spent ~100 + fee

    def test_open_trade_requires_market_price(self, paper_mode):
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None

    def test_insufficient_balance_fails(self, paper_mode):
        assert executor.open_trade("BTC-USD", 10_000.0, 1.5, 0.7,
                                   market_price=67000.0) is None

    def test_round_trip_profit(self, paper_mode):
        pos = executor.open_trade("BTC-USD", 200.0, 1.5, 0.7, market_price=67000.0)
        pnl = executor.close_trade("BTC-USD", pos["base_size"], pos["tp_price"],
                                   "TP", entry_price=pos["entry_price"])
        # 1.5% gross on ~$200 = ~$3, minus ~0.8% fees (~$1.60) -> ~+$1.30
        assert pnl is not None and pnl > 0

    def test_round_trip_loss(self, paper_mode):
        pos = executor.open_trade("BTC-USD", 200.0, 1.5, 0.7, market_price=67000.0)
        pnl = executor.close_trade("BTC-USD", pos["base_size"], pos["sl_price"],
                                   "SL", entry_price=pos["entry_price"])
        assert pnl is not None and pnl < 0

    def test_balance_reflects_round_trip(self, paper_mode):
        pos = executor.open_trade("BTC-USD", 200.0, 1.5, 0.7, market_price=67000.0)
        executor.close_trade("BTC-USD", pos["base_size"], pos["tp_price"], "TP",
                             entry_price=pos["entry_price"])
        # Wallet grew: profit cleared fees
        assert executor.get_usdc_balance() > 500.0

    def test_poll_close_is_noop_in_paper(self, paper_mode):
        assert executor.poll_close({"bracket_order_id": "x", "entry_price": 1}) is None


class TestLiveMode:
    def _stub_market(self, client, ask="67000.00", increment="0.00000001"):
        client.get_best_bid_ask.return_value = {
            "pricebooks": [{"asks": [{"price": ask}], "bids": [{"price": ask}]}]
        }
        client.get_product.return_value = {"base_increment": increment}

    def test_open_trade_places_limit_buy(self, live_mode):
        self._stub_market(live_mode)
        pos = executor.open_trade("BTC-USD", 100.0, 1.5, 0.7)
        assert pos is not None
        live_mode.limit_order_gtc_buy.assert_called_once()
        kwargs = live_mode.limit_order_gtc_buy.call_args.kwargs
        assert kwargs["product_id"] == "BTC-USD"
        assert float(kwargs["limit_price"]) == pytest.approx(67000 * 1.0001, abs=0.01)
        assert float(kwargs["base_size"]) > 0

    def test_open_trade_respects_base_increment(self, live_mode):
        self._stub_market(live_mode, increment="0.001")
        pos = executor.open_trade("BTC-USD", 100.0, 1.5, 0.7)
        assert pos is not None
        base_size = float(
            live_mode.limit_order_gtc_buy.call_args.kwargs["base_size"]
        )
        # multiple of 0.001
        assert abs(base_size * 1000 - round(base_size * 1000)) < 1e-9

    def test_open_trade_handles_sdk_objects(self, live_mode):
        ask = SimpleNamespace(price="67000.00")
        book = SimpleNamespace(pricebooks=[SimpleNamespace(asks=[ask], bids=[ask])])
        live_mode.get_best_bid_ask.return_value = book
        live_mode.get_product.return_value = SimpleNamespace(
            base_increment="0.00000001"
        )
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is not None

    def test_open_trade_api_error_returns_none(self, live_mode):
        live_mode.get_best_bid_ask.side_effect = RuntimeError("API down")
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None

    def test_wide_spread_skips_entry(self, live_mode):
        # ~1% spread, well over the 0.25% default cap -> no order
        live_mode.get_best_bid_ask.return_value = {
            "pricebooks": [{"asks": [{"price": "100.0"}], "bids": [{"price": "99.0"}]}]
        }
        live_mode.get_product.return_value = {"base_increment": "0.00000001"}
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None
        live_mode.limit_order_gtc_buy.assert_not_called()

    def test_tight_spread_allows_entry(self, live_mode):
        self._stub_market(live_mode)  # bid == ask, zero spread
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is not None
        live_mode.limit_order_gtc_buy.assert_called_once()

    def test_open_trade_rejected_order_returns_none(self, live_mode):
        self._stub_market(live_mode)
        live_mode.limit_order_gtc_buy.return_value = _create_fail("insufficient funds")
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None
        live_mode.trigger_bracket_order_gtc_sell.assert_not_called()

    def test_open_trade_uses_real_average_fill_price(self, live_mode):
        self._stub_market(live_mode)
        live_mode.get_order.return_value = _order("FILLED", "0.001", "67010.00")
        pos = executor.open_trade("BTC-USD", 100.0, 1.5, 0.7)
        assert pos is not None
        assert pos["entry_price"] == pytest.approx(67010.00)
        # TP/SL derived from the *actual* fill, not the limit price
        assert pos["tp_price"] == pytest.approx(round(67010 * 1.015, 2))
        assert pos["sl_price"] == pytest.approx(round(67010 * 0.993, 2))

    def test_unfilled_entry_cancels_and_returns_none(self, live_mode):
        self._stub_market(live_mode)
        live_mode.get_order.return_value = _order("OPEN", "0", "0")
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None
        live_mode.cancel_orders.assert_called_once_with(order_ids=["entry-1"])
        live_mode.trigger_bracket_order_gtc_sell.assert_not_called()

    def test_partial_fill_keeps_filled_portion(self, live_mode):
        self._stub_market(live_mode)
        live_mode.get_order.return_value = _order("OPEN", "0.0005", "67010.00")
        pos = executor.open_trade("BTC-USD", 100.0, 1.5, 0.7)
        assert pos is not None
        assert pos["base_size"] == pytest.approx(0.0005)
        live_mode.cancel_orders.assert_called_once()  # remainder cancelled
        bracket_kwargs = live_mode.trigger_bracket_order_gtc_sell.call_args.kwargs
        assert float(bracket_kwargs["base_size"]) == pytest.approx(0.0005)

    def test_bracket_armed_with_tp_and_sl(self, live_mode):
        self._stub_market(live_mode)
        live_mode.get_order.return_value = _order("FILLED", "0.001", "67000.00")
        pos = executor.open_trade("BTC-USD", 100.0, 1.5, 0.7)
        assert pos is not None
        assert pos["bracket_order_id"] == "bracket-1"
        kwargs = live_mode.trigger_bracket_order_gtc_sell.call_args.kwargs
        assert kwargs["product_id"] == "BTC-USD"
        assert float(kwargs["limit_price"]) == pytest.approx(round(67000 * 1.015, 2))
        assert float(kwargs["stop_trigger_price"]) == pytest.approx(
            round(67000 * 0.993, 2)
        )

    def test_bracket_failure_flattens_and_returns_none(self, live_mode):
        self._stub_market(live_mode)
        live_mode.trigger_bracket_order_gtc_sell.return_value = _create_fail("nope")
        assert executor.open_trade("BTC-USD", 100.0, 1.5, 0.7) is None
        # position flattened via a sell
        live_mode.limit_order_gtc_sell.assert_called_once()

    def test_close_trade_cancels_then_sells(self, live_mode):
        pnl = executor.close_trade("BTC-USD", 0.001, 68000.0, "TP",
                                   entry_price=67000.0, open_order_ids=["abc"])
        live_mode.cancel_orders.assert_called_once_with(order_ids=["abc"])
        live_mode.limit_order_gtc_sell.assert_called_once()
        kwargs = live_mode.limit_order_gtc_sell.call_args.kwargs
        assert float(kwargs["limit_price"]) == pytest.approx(68000 * 0.9999, abs=0.01)
        assert pnl is not None

    def test_close_trade_pnl_net_of_fees(self, live_mode):
        # avg "0" -> close falls back to the limit exit price
        pnl = executor.close_trade("BTC-USD", 1.0, 68000.0, "TP",
                                   entry_price=67000.0)
        exit_price = round(68000 * 0.9999, 2)
        gross = exit_price - 67000.0
        fees = (67000.0 + exit_price) * executor.fee_rate()
        assert pnl == pytest.approx(gross - fees)

    def test_close_trade_uses_real_fill_price(self, live_mode):
        live_mode.get_order.return_value = _order("FILLED", "1.0", "67950.00")
        pnl = executor.close_trade("BTC-USD", 1.0, 68000.0, "TP",
                                   entry_price=67000.0)
        gross = 67950.0 - 67000.0
        fees = (67000.0 + 67950.0) * executor.fee_rate()
        assert pnl == pytest.approx(gross - fees)

    def test_get_balance_parses_accounts(self, live_mode):
        live_mode.get_accounts.return_value = {
            "accounts": [
                {"currency": "BTC", "available_balance": {"value": "0.5"}},
                {"currency": "USDC", "available_balance": {"value": "432.10"}},
            ]
        }
        assert executor.get_usdc_balance() == 432.10

    def test_get_balance_no_usdc_account(self, live_mode):
        live_mode.get_accounts.return_value = {"accounts": []}
        assert executor.get_usdc_balance() == 0.0

    def test_get_balance_api_error_returns_zero(self, live_mode):
        live_mode.get_accounts.side_effect = RuntimeError("API down")
        assert executor.get_usdc_balance() == 0.0


class TestPollClose:
    POS = {"entry_price": 67000.0, "base_size": 0.001, "bracket_order_id": "bracket-1"}

    def test_open_bracket_returns_none(self, live_mode):
        live_mode.get_order.return_value = _order("OPEN", "0", "0")
        assert executor.poll_close(self.POS) is None

    def test_no_bracket_id_returns_none(self, live_mode):
        assert executor.poll_close({"entry_price": 1.0, "base_size": 1.0}) is None

    def test_tp_fill_reports_profit(self, live_mode):
        live_mode.get_order.return_value = _order("FILLED", "0.001", "68000.00")
        result = executor.poll_close(self.POS)
        assert result["reason"] == "TP"
        assert result["exit_price"] == pytest.approx(68000.0)
        assert result["pnl"] > 0

    def test_sl_fill_reports_loss(self, live_mode):
        live_mode.get_order.return_value = _order("FILLED", "0.001", "66000.00")
        result = executor.poll_close(self.POS)
        assert result["reason"] == "SL"
        assert result["pnl"] < 0

    def test_cancelled_bracket_flags_unprotected(self, live_mode):
        live_mode.get_order.return_value = _order("CANCELLED", "0", "0")
        assert executor.poll_close(self.POS) == {"reason": "UNPROTECTED"}


class TestPriceRounding:
    def test_btc_keeps_two_decimals(self):
        assert executor.round_price(63450.817) == pytest.approx(63450.82)

    def test_subdollar_pair_keeps_precision(self):
        # The old bug: round(0.1855, 2) == 0.19 == round(0.1900, 2) -> entry==exit
        assert executor.round_price(0.18548) != executor.round_price(0.19002)
        assert executor.round_price(0.18548) == pytest.approx(0.18548, abs=1e-6)

    def test_quote_increment_used_when_given(self):
        assert executor.round_price(0.123456, "0.0001") == pytest.approx(0.1235)

    def test_subdollar_round_trip_realizes_real_move(self, paper_mode):
        # XLM-like: enter at 0.19, exit at 0.1855 -> a real ~2.4% loss, not just fees
        pos = executor.open_trade("XLM-USD", 50.0, 1.5, 0.7, market_price=0.19)
        assert pos is not None
        pnl = executor.close_trade("XLM-USD", pos["base_size"], 0.1855, "SL",
                                   entry_price=pos["entry_price"])
        # ~2.4% of ~$50 is well over a dollar — far more than the ~$0.40 fee
        assert pnl < -0.8


class TestFees:
    def test_estimate_fees_uses_effective_rate(self):
        # $100 in, $100 out at the configured per-side rate
        expected = 200.0 * executor.fee_rate()
        assert executor.estimate_fees(100.0, 100.0, 1.0) == pytest.approx(expected)

    def test_default_is_taker(self):
        # The bot places marketable limit orders -> taker fee by default
        config.reload()
        assert config.ORDER_TYPE == "taker"
        assert executor.fee_rate() == pytest.approx(0.006)

    def test_maker_order_type_is_cheaper(self, monkeypatch):
        monkeypatch.setenv("ORDER_TYPE", "maker")
        config.reload()
        assert executor.fee_rate() == pytest.approx(0.004)

    def test_coinbase_one_rebate_reduces_fee(self, monkeypatch):
        # 25% rebate on the 0.60% taker fee -> 0.45% per side
        monkeypatch.setenv("ORDER_TYPE", "taker")
        monkeypatch.setenv("FEE_REBATE_PCT", "25")
        config.reload()
        assert executor.fee_rate() == pytest.approx(0.0045)
        assert config.ROUND_TRIP_FEE_PCT == pytest.approx(0.90)
