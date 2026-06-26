"""Tests for solana_bot/config.py"""
import os
import pytest
import config


def test_defaults_are_sane(monkeypatch):
    # Clear live .env overrides so we test the compiled-in defaults
    monkeypatch.delenv("SOLANA_PAPER", raising=False)
    config.reload()
    assert config.PAPER is True
    assert config.CAPITAL_USDC > 0
    assert config.TRADE_SIZE_USDC > 0
    assert config.MAX_CONCURRENT >= 1
    assert config.MIN_SCORE >= 0
    assert config.ROUND_TRIP_FEE_PCT == pytest.approx(config.EFFECTIVE_FEE_PCT * 2)
    assert config.SLIPPAGE_PCT == pytest.approx(config.SLIPPAGE_BPS / 100.0)
    config.reload()  # restore


def test_reload_picks_up_env(monkeypatch):
    monkeypatch.setenv("SOLANA_CAPITAL", "999")
    monkeypatch.setenv("SOLANA_MIN_SCORE", "8")
    monkeypatch.setenv("SOLANA_PAPER", "true")
    config.reload()
    assert config.CAPITAL_USDC == 999.0
    assert config.MIN_SCORE == 8
    config.reload()  # restore


def test_validate_passes_in_paper_mode(monkeypatch):
    monkeypatch.setenv("SOLANA_PAPER", "true")
    config.reload()
    config.validate()  # should not raise


def test_validate_raises_without_wallet_in_live_mode(monkeypatch):
    monkeypatch.setenv("SOLANA_PAPER", "false")
    monkeypatch.setenv("SOLANA_WALLET_KEY", "")
    config.reload()
    with pytest.raises(ValueError, match="SOLANA_WALLET_KEY"):
        config.validate()
    monkeypatch.setenv("SOLANA_PAPER", "true")
    config.reload()


def test_pairs_parsed_from_env(monkeypatch):
    monkeypatch.setenv("SOLANA_PAIRS", "jto,bonk,JUP")
    config.reload()
    assert config.PAIRS == ["JTO", "BONK", "JUP"]
    config.reload()


def test_default_pairs_non_empty():
    assert len(config.PAIRS) >= 1


def test_effective_fee_calculation(monkeypatch):
    monkeypatch.setenv("SOLANA_FEE_PCT", "0.30")
    config.reload()
    assert config.EFFECTIVE_FEE_PCT == pytest.approx(0.30)
    assert config.ROUND_TRIP_FEE_PCT == pytest.approx(0.60)
    config.reload()
