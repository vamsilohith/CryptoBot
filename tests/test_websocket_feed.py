import json

import config
import websocket_feed
from websocket_feed import MAX_PRICES, CoinbaseFeed, SimulatedFeed


def make_feed(pairs=("BTC-USD",), received=None):
    cb = (lambda p, price: received.append((p, price))) if received is not None else None
    return CoinbaseFeed(list(pairs), cb)


def ticker_message(price, product_id="BTC-USD"):
    return json.dumps({
        "channel": "ticker",
        "events": [{"type": "update",
                    "tickers": [{"product_id": product_id, "price": str(price)}]}],
    })


class TestMessageParsing:
    def test_ticker_price_extracted_and_callback_fired(self):
        received = []
        feed = make_feed(received=received)
        feed._on_message(None, ticker_message(67123.45))
        assert feed.last_price_for("BTC-USD") == 67123.45
        assert feed.prices_for("BTC-USD") == [67123.45]
        assert received == [("BTC-USD", 67123.45)]

    def test_routes_each_pair_independently(self):
        received = []
        feed = make_feed(pairs=("BTC-USD", "ETH-USD"), received=received)
        feed._on_message(None, ticker_message(67000.0, "BTC-USD"))
        feed._on_message(None, ticker_message(3100.0, "ETH-USD"))
        assert feed.last_price_for("BTC-USD") == 67000.0
        assert feed.last_price_for("ETH-USD") == 3100.0
        assert ("ETH-USD", 3100.0) in received

    def test_unsubscribed_product_ignored(self):
        feed = make_feed(pairs=("BTC-USD",))
        feed._on_message(None, ticker_message(2000.0, product_id="ETH-USD"))
        assert feed.prices_for("BTC-USD") == []

    def test_non_ticker_message_ignored(self):
        feed = make_feed()
        feed._on_message(None, json.dumps({"channel": "subscriptions", "events": []}))
        assert feed.prices_for("BTC-USD") == []

    def test_malformed_json_ignored(self):
        feed = make_feed()
        feed._on_message(None, "{not json")
        assert feed.prices_for("BTC-USD") == []

    def test_bad_price_value_ignored(self):
        feed = make_feed()
        feed._on_message(None, json.dumps({
            "channel": "ticker",
            "events": [{"tickers": [{"product_id": "BTC-USD", "price": "oops"}]}],
        }))
        assert feed.prices_for("BTC-USD") == []

    def test_price_list_trimmed_to_max(self):
        feed = make_feed()
        clock = {"m": 0}
        feed._now = lambda: clock["m"] * 60  # advance a full minute each push
        for i in range(MAX_PRICES + 25):
            clock["m"] = i
            feed._push_price("BTC-USD", 100.0 + i)
        assert len(feed.prices_for("BTC-USD")) == MAX_PRICES
        assert feed.prices_for("BTC-USD")[-1] == 100.0 + MAX_PRICES + 24

    def test_ticks_fold_into_one_minute_bars(self):
        feed = make_feed()
        clock = {"t": 1000.0}
        feed._now = lambda: clock["t"]
        # three ticks in the same minute -> one bar, holding the latest close
        feed._push_price("BTC-USD", 100.0)
        feed._push_price("BTC-USD", 101.0)
        feed._push_price("BTC-USD", 102.0)
        assert feed.prices_for("BTC-USD") == [102.0]
        assert feed.last_price_for("BTC-USD") == 102.0  # last_price tracks every tick
        # next minute -> a new bar is appended
        clock["t"] += 60
        feed._push_price("BTC-USD", 103.0)
        assert feed.prices_for("BTC-USD") == [102.0, 103.0]

    def test_callback_exception_does_not_break_feed(self):
        def bad_cb(pair, price):
            raise RuntimeError("boom")
        feed = CoinbaseFeed(["BTC-USD"], bad_cb)
        feed._on_message(None, ticker_message(67000.0))
        assert feed.last_price_for("BTC-USD") == 67000.0


class TestSubscribeMessage:
    def test_subscribe_format(self, monkeypatch):
        monkeypatch.setattr(websocket_feed, "_build_jwt", lambda: None)
        msg = json.loads(make_feed(pairs=("BTC-USD", "ETH-USD"))._subscribe_message())
        assert msg["type"] == "subscribe"
        assert msg["channel"] == "ticker"
        assert msg["product_ids"] == ["BTC-USD", "ETH-USD"]
        assert "jwt" not in msg

    def test_subscribe_includes_jwt_when_available(self, monkeypatch):
        monkeypatch.setattr(websocket_feed, "_build_jwt", lambda: "fake.jwt.token")
        msg = json.loads(make_feed()._subscribe_message())
        assert msg["jwt"] == "fake.jwt.token"

    def test_no_jwt_with_placeholder_keys(self, monkeypatch):
        monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/your-org-id/apiKeys/x")
        monkeypatch.setenv("COINBASE_PRIVATE_KEY", "key")
        config.reload()
        try:
            assert websocket_feed._build_jwt() is None
        finally:
            config.reload()


class TestSeedHistory:
    def test_seed_parses_candles_oldest_first(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"candles": [
                    {"start": "300", "close": "103"},
                    {"start": "100", "close": "101"},
                    {"start": "200", "close": "102"},
                ]}

        monkeypatch.setattr(websocket_feed.requests, "get",
                            lambda *a, **k: FakeResponse())
        feed = make_feed()
        feed.seed_history()
        assert feed.prices_for("BTC-USD") == [101.0, 102.0, 103.0]
        assert feed.last_price_for("BTC-USD") == 103.0

    def test_seed_failure_is_non_fatal(self, monkeypatch):
        def boom(*a, **k):
            raise OSError("offline")
        monkeypatch.setattr(websocket_feed.requests, "get", boom)
        feed = make_feed()
        feed.seed_history()
        assert feed.prices_for("BTC-USD") == []


class TestSimulatedFeed:
    def test_seed_generates_full_history_per_pair(self):
        feed = SimulatedFeed(["BTC-USD", "ETH-USD"], None, seed=42)
        feed.seed_history()
        for pair in ("BTC-USD", "ETH-USD"):
            assert len(feed.prices_for(pair)) == MAX_PRICES
            assert all(p > 0 for p in feed.prices_for(pair))
            assert feed.last_price_for(pair) == feed.prices_for(pair)[-1]

    def test_deterministic_with_seed(self):
        a = SimulatedFeed(["BTC-USD"], None, seed=42)
        b = SimulatedFeed(["BTC-USD"], None, seed=42)
        a.seed_history()
        b.seed_history()
        assert a.prices_for("BTC-USD") == b.prices_for("BTC-USD")
