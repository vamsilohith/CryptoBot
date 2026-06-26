import pytest

import config


@pytest.fixture(autouse=True)
def restore_config():
    yield
    config.reload()


def test_defaults(monkeypatch):
    for var in ("SANDBOX", "PAPER", "CAPITAL", "PROFIT_TARGET", "SESSION_HOURS",
                "PAIR", "PAIRS", "MIN_SCORE", "MAX_CONCURRENT", "MAX_HOLD_MINUTES"):
        monkeypatch.delenv(var, raising=False)
    config.reload()
    assert config.SANDBOX is True
    assert config.PAPER is True
    assert config.CAPITAL == 500.0
    assert config.PROFIT_TARGET == 300.0
    assert config.SESSION_HOURS == 7
    assert config.PAIR == "BTC-USD"
    assert config.MIN_SCORE == 6
    # No PAIRS/PAIR set -> scan the default universe
    assert config.PAIRS == config.DEFAULT_PAIRS
    assert config.MAX_CONCURRENT == 3
    assert config.MAX_HOLD_MINUTES == 15


def test_pairs_parsed_from_env(monkeypatch):
    monkeypatch.delenv("PAIR", raising=False)
    monkeypatch.setenv("PAIRS", " btc-usd, eth-usd ,sol-usd ")
    config.reload()
    assert config.PAIRS == ["BTC-USD", "ETH-USD", "SOL-USD"]
    assert config.PAIR == "BTC-USD"  # first pair stays as primary


def test_single_pair_env_makes_one_element_list(monkeypatch):
    monkeypatch.delenv("PAIRS", raising=False)
    monkeypatch.setenv("PAIR", "ETH-USD")
    config.reload()
    assert config.PAIRS == ["ETH-USD"]


def test_pairs_wins_over_pair(monkeypatch):
    monkeypatch.setenv("PAIR", "BTC-USD")
    monkeypatch.setenv("PAIRS", "SOL-USD,XRP-USD")
    config.reload()
    assert config.PAIRS == ["SOL-USD", "XRP-USD"]
    assert config.PAIR == "SOL-USD"


def test_max_concurrent_floor(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT", "0")
    config.reload()
    assert config.MAX_CONCURRENT == 1  # never below 1


def test_regime_defaults(monkeypatch):
    for v in ("REGIME_VOLATILE_ATR", "REGIME_TRENDING_ATR", "REGIME_TRENDING_EMA"):
        monkeypatch.delenv(v, raising=False)
    config.reload()
    assert config.REGIME_VOLATILE_ATR == 0.8
    assert config.REGIME_TRENDING_ATR == 0.4
    assert config.REGIME_TRENDING_EMA == 0.15


def test_regime_thresholds_overridable(monkeypatch):
    monkeypatch.setenv("REGIME_TRENDING_ATR", "0.12")
    monkeypatch.setenv("REGIME_VOLATILE_ATR", "0.25")
    config.reload()
    assert config.REGIME_TRENDING_ATR == 0.12
    assert config.REGIME_VOLATILE_ATR == 0.25


def test_sandbox_urls(monkeypatch):
    monkeypatch.setenv("SANDBOX", "true")
    config.reload()
    assert config.REST_URL == "https://api-sandbox.coinbase.com"
    assert config.WS_URL == "wss://advanced-trade-ws-sandbox.coinbase.com"


def test_live_urls(monkeypatch):
    monkeypatch.setenv("SANDBOX", "false")
    config.reload()
    assert config.REST_URL == "https://api.coinbase.com"
    assert config.WS_URL == "wss://advanced-trade-ws.coinbase.com"


def test_private_key_newline_unescaping(monkeypatch):
    monkeypatch.setenv(
        "COINBASE_PRIVATE_KEY",
        "-----BEGIN EC PRIVATE KEY-----\\nabc\\n-----END EC PRIVATE KEY-----",
    )
    config.reload()
    assert "\n" in config.COINBASE_PRIVATE_KEY
    assert "\\n" not in config.COINBASE_PRIVATE_KEY


def test_validate_passes_in_paper_mode(monkeypatch):
    monkeypatch.setenv("PAPER", "true")
    monkeypatch.delenv("COINBASE_API_KEY_NAME", raising=False)
    monkeypatch.delenv("COINBASE_PRIVATE_KEY", raising=False)
    config.reload()
    config.validate()  # must not raise


def test_validate_rejects_missing_keys_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "")
    monkeypatch.setenv("COINBASE_PRIVATE_KEY", "")
    config.reload()
    with pytest.raises(ValueError, match="COINBASE_API_KEY_NAME"):
        config.validate()


def test_validate_rejects_placeholder_keys_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv(
        "COINBASE_API_KEY_NAME", "organizations/your-org-id/apiKeys/your-key-id"
    )
    monkeypatch.setenv(
        "COINBASE_PRIVATE_KEY",
        "-----BEGIN EC PRIVATE KEY-----\\nabc\\n-----END EC PRIVATE KEY-----",
    )
    config.reload()
    with pytest.raises(ValueError, match="placeholder"):
        config.validate()


def test_validate_accepts_real_looking_keys_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/abc123/apiKeys/xyz789")
    monkeypatch.setenv(
        "COINBASE_PRIVATE_KEY",
        "-----BEGIN EC PRIVATE KEY-----\\nabc\\n-----END EC PRIVATE KEY-----",
    )
    config.reload()
    config.validate()  # must not raise


def test_validate_accepts_base64_ed25519_key_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/abc123/apiKeys/xyz789")
    monkeypatch.setenv(
        "COINBASE_PRIVATE_KEY",
        "dGhpc2lzYWZha2ViYXNlNjRlZDI1NTE5a2V5Zm9ydGVzdGluZ29ubHkxMjM0NTY3OD09",
    )
    config.reload()
    config.validate()  # must not raise


def test_validate_rejects_placeholder_private_key_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/abc123/apiKeys/xyz789")
    monkeypatch.setenv(
        "COINBASE_PRIVATE_KEY",
        "-----BEGIN EC PRIVATE KEY-----\\n...\\n-----END EC PRIVATE KEY-----",
    )
    config.reload()
    with pytest.raises(ValueError, match="placeholder"):
        config.validate()


def test_validate_rejects_garbage_private_key_when_live(monkeypatch):
    monkeypatch.setenv("PAPER", "false")
    monkeypatch.setenv("COINBASE_API_KEY_NAME", "organizations/abc123/apiKeys/xyz789")
    monkeypatch.setenv("COINBASE_PRIVATE_KEY", "shortkey")
    config.reload()
    with pytest.raises(ValueError, match="does not look like"):
        config.validate()
