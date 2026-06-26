# NEXUS SCALPER — Coinbase Advanced Trade Edition

AI crypto scalping bot for Coinbase Advanced Trade (Texas-compliant).
Streams 1-minute prices over WebSocket, scores them with a 6-signal engine
(RSI, MACD, EMA stack, Bollinger, Stochastic RSI, momentum), and fires
fee-adjusted limit trades when the score clears `MIN_SCORE`.

> ⚠ **WARNING:** Crypto trading carries risk of loss. Always test in
> paper/sandbox mode first.

## Project layout

| File | Purpose |
|------|---------|
| `config.py` | Loads `.env`, picks sandbox/live URLs, validates keys |
| `indicators.py` | Pure-Python RSI, EMA, MACD, Bollinger, StochRSI, ATR, momentum |
| `scorer.py` | 0–11 signal score, regime detection, fee-adjusted TP/SL |
| `executor.py` | Limit orders via `coinbase-advanced-py` (or simulated paper fills) |
| `websocket_feed.py` | Live ticker feed + REST candle seeding; offline `SimulatedFeed` |
| `main.py` | Bot loop: entry, TP/SL exits, status line, session summary |
| `tests/` | Full pytest suite (Coinbase SDK mocked — no keys needed) |

## Quick start (no API keys needed)

```powershell
pip install -r requirements.txt

# Run the test suite
python -m pytest tests/ -v

# Fully offline end-to-end run (random-walk prices, simulated fills)
python main.py --simulate

# Paper mode with REAL Coinbase market data (public feed, simulated fills)
# Set SANDBOX=false in .env so the public live feed is used, keep PAPER=true
python main.py
```

## Trading modes

| Mode | `.env` settings | Keys needed | Money at risk |
|------|-----------------|-------------|---------------|
| Simulate | `python main.py --simulate` | No | No |
| Paper | `PAPER=true` | No | No (fills simulated locally) |
| Sandbox | `PAPER=false`, `SANDBOX=true` | Sandbox keys | No (virtual funds) |
| **Live** | `PAPER=false`, `SANDBOX=false` | Live keys | **YES** |

## Adding your API keys (later)

1. Coinbase.com → profile → Settings → API → **New API Key**
2. Permissions: **View + Trade** only — NEVER enable withdrawals
3. Copy `.env.example` to `.env` and fill in:
   - `COINBASE_API_KEY_NAME` — `organizations/.../apiKeys/...`
   - `COINBASE_PRIVATE_KEY` — the EC private key (keep the `\n` escapes on one line)
4. For sandbox keys: portal.cdp.coinbase.com → create project → sandbox keys
5. Set `PAPER=false` (and `SANDBOX=true` for the first real-API test)

## Strategy summary

- **Score (0–11):** RSI (±2), MACD (±2), EMA 5/9/21 stack (±2),
  Bollinger position (±2), StochRSI (±2), momentum (±1)
- **BUY** only when score ≥ `MIN_SCORE` (default 6) **and** the market is
  not ranging
- **Fee-adjusted targets** (Coinbase ~0.8% round-trip maker fees):
  - Trending: TP `max(1.5%, 2.0×ATR%)`, SL `max(0.7%, 0.9×ATR%)`
  - Volatile: TP `max(2.0%, 2.5×ATR%)`, SL `max(1.0%, 1.2×ATR%)`
  - Ranging: **skip** — a 0.3% move can't beat 0.8% fees
- **Limit orders only** (maker 0.4% vs taker 0.6%): buys at ask×1.0001,
  sells at bid×0.9999 for fast fills
- **Position size:** `confidence% × (capital + session profit)`, capped at
  available USDC balance
- **Session stops:** profit ≥ `PROFIT_TARGET`, elapsed ≥ `SESSION_HOURS`,
  or Ctrl+C (open position is closed on shutdown)

## Sandbox testing checklist (from the build guide)

1. portal.cdp.coinbase.com → create sandbox API keys
2. `.env`: `SANDBOX=true`, `PAPER=false`, `PAIR=BTC-USD`
3. Temporarily lower `MIN_SCORE=4` and `PROFIT_TARGET=5` to trigger trades fast
4. Verify BUY appears in the sandbox dashboard, then TP/SL sells fire
5. Restore `MIN_SCORE=6`, `PROFIT_TARGET=300`, switch to live keys when ready
