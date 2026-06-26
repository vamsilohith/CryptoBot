"""3-day OOS simulation using the ML backtest engine.

Uses the last 4320 bars (~3 days of 1-min data) as OOS test window.
Everything before the last 4320 bars is training data.
Compounding: 25% of balance per trade (starting from $25 -> ~$6.25 first trade).
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import ml_backtest, ml_scorer

DATA_DIR  = ml_scorer.DATA_DIR
CAPITAL   = 25.0
TEST_BARS = 4320   # last 3 days @ 1-min bars

SYMBOLS = ["JTO", "BONK", "JUP", "PYTH", "WIF", "DRIFT", "KMNO", "POPCAT", "RAY", "WBTC"]

print(f"3-DAY OOS SIMULATION  |  capital=${CAPITAL}  compound={ml_backtest.COMPOUND_PCT*100:.0f}%/trade")
print(f"Test window: last {TEST_BARS} bars per token (~3 days)")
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

    min_bars = TEST_BARS + ml_scorer.WARM_UP + 200
    if n < min_bars:
        print(f"  {sym}: only {n} bars, need {min_bars} — skipped")
        continue

    # Split so exactly the last TEST_BARS bars are OOS
    train_split = (n - TEST_BARS) / n

    print(f"  {sym}: {n} total bars | train={n - TEST_BARS}  OOS={TEST_BARS}", flush=True)
    r = ml_backtest._run_symbol(
        sym, candles, CAPITAL,
        compound_pct=ml_backtest.COMPOUND_PCT * 100,
        train_split=train_split,
    )
    results.append(r)

if not results:
    print("No results — check that CSVs exist in solana_bot/data/")
    sys.exit(1)

# ── per-token summary ──────────────────────────────────────────────────────────
print()
print("-" * 72)
print(f"{'Token':<8} {'Trades':>7} {'Win%':>6} {'P&L (USDC)':>12} {'Ret%':>8} {'MaxDD':>8}  Gate")
print("-" * 72)

total_trades = total_wins = 0
total_pnl = 0.0

for r in results:
    sym = r["symbol"]
    _tcfg = ml_scorer.TOKEN_TRAIN_CONFIGS.get(sym, {})
    brier_thresh = 0.25 if _tcfg.get("label_mode") == "path_dependent" else 0.22
    model_ok = r["oos_brier"] < brier_thresh and r["oos_auc"] > 0.58
    profitable = r["total_pnl"] > 0
    gate = "PASS" if model_ok and profitable else ("MODEL-FAIL" if not model_ok else "LOSS")

    print(f"{sym:<8} {r['trades']:>7} {r['win_rate']:>5.1f}%  "
          f"${r['total_pnl']:>+10.4f} {r['total_return_pct']:>+7.2f}%  "
          f"${r['max_dd']:>6.2f}  {gate}")
    total_trades += r["trades"]
    total_wins   += r["wins"]
    total_pnl    += r["total_pnl"]

total_wr = total_wins / total_trades * 100 if total_trades else 0
print("-" * 72)
print(f"{'TOTAL':<8} {total_trades:>7} {total_wr:>5.1f}%  ${total_pnl:>+10.4f}")
print(f"\nWallet: ${CAPITAL:.2f} -> ${CAPITAL + total_pnl:.4f} USDC")
print(f"Net:    {total_pnl / CAPITAL * 100:+.2f}%  over 3 days")

print()
print("Model quality (OOS):")
print(f"  {'Token':<8} {'Brier':>7} {'AUC':>7}  (lower Brier + higher AUC = better)")
for r in results:
    sym = r["symbol"]
    _tcfg = ml_scorer.TOKEN_TRAIN_CONFIGS.get(sym, {})
    brier_thresh = 0.25 if _tcfg.get("label_mode") == "path_dependent" else 0.22
    flag = "ok" if r["oos_brier"] < brier_thresh and r["oos_auc"] > 0.58 else "!!"
    print(f"  {sym:<8} {r['oos_brier']:>7.4f} {r['oos_auc']:>7.4f}  [{flag}]")
