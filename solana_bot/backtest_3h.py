"""Quick 3-hour OOS backtest — uses only the last 180 bars as test window."""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import ml_backtest, ml_scorer

DATA_DIR  = ml_scorer.DATA_DIR
CAPITAL   = 25.0
TEST_BARS = 180   # last 3 hours @ 1-min bars

SYMBOLS = ["JTO", "BONK", "JUP", "PYTH", "WIF", "DRIFT", "KMNO", "POPCAT", "RAY", "WBTC"]

print(f"3-HOUR OOS SIMULATION  |  capital=${CAPITAL}  TEST_BARS={TEST_BARS} (last 3 hrs)")
print(f"Fees: {ml_backtest.config.ROUND_TRIP_FEE_PCT}% round-trip  |  Slippage: {ml_backtest.config.SLIPPAGE_PCT}%/side")
print("-" * 72)

results = []
for sym in SYMBOLS:
    path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
    if not os.path.exists(path):
        print(f"  {sym}: no CSV — skipped")
        continue
    candles = ml_scorer.load_candles(path)
    n = len(candles)
    min_bars = TEST_BARS + ml_scorer.WARM_UP + 50
    if n < min_bars:
        print(f"  {sym}: only {n} bars, need {min_bars} — skipped")
        continue
    train_split = (n - TEST_BARS) / n
    print(f"  {sym}: {n} total bars | train={n - TEST_BARS}  OOS={TEST_BARS}", flush=True)
    r = ml_backtest._run_symbol(sym, candles, CAPITAL,
                                compound_pct=ml_backtest.COMPOUND_PCT * 100,
                                train_split=train_split)
    results.append(r)

if not results:
    print("No results — check CSVs in solana_bot/data/")
    sys.exit(1)

print()
print("-" * 72)
print(f"{'Token':<8} {'Trades':>7} {'Win%':>6} {'P&L (USDC)':>12} {'Ret%':>8}  Gate")
print("-" * 72)

tot_trades = tot_wins = 0
tot_pnl = 0.0
for r in results:
    sym = r["symbol"]
    gate = "PASS" if r["total_pnl"] > 0 and r["win_rate"] >= 50 else "LOSS"
    print(f"{sym:<8} {r['trades']:>7} {r['win_rate']:>5.1f}%  "
          f"${r['total_pnl']:>+10.4f} {r['total_return_pct']:>+7.2f}%  {gate}")
    tot_trades += r["trades"]
    tot_wins   += r["wins"]
    tot_pnl    += r["total_pnl"]

tot_wr = tot_wins / tot_trades * 100 if tot_trades else 0
print("-" * 72)
print(f"{'TOTAL':<8} {tot_trades:>7} {tot_wr:>5.1f}%  ${tot_pnl:>+10.4f}")
print(f"Net:    {tot_pnl / CAPITAL * 100:+.2f}% over 3 hours")
