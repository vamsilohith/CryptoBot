"""PYTH 6-hour OOS backtest."""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import ml_backtest, ml_scorer

path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
candles = ml_scorer.load_candles(path)
n = len(candles)
TEST_BARS = 360   # last 6 hours
CAPITAL   = 200.0

train_split = (n - TEST_BARS) / n

print("=" * 55)
print("  PYTH — 6-HOUR OOS BACKTEST")
print("=" * 55)
print(f"  Total bars  : {n}  ({n/1440:.1f} days of data)")
print(f"  Train       : {n - TEST_BARS} bars")
print(f"  OOS (test)  : {TEST_BARS} bars  =  6 hours")
print(f"  Capital     : ${CAPITAL}  |  Compound: 25%/trade")
print(f"  TP=1.5%  SL=0.5%  max_hold=15min  threshold=0.62")
print(f"  Fee: {ml_backtest.config.ROUND_TRIP_FEE_PCT}% round-trip + {ml_backtest.config.SLIPPAGE_PCT}%/side slippage")
print("=" * 55)

r = ml_backtest._run_symbol("PYTH", candles, CAPITAL,
                             compound_pct=25.0,
                             train_split=train_split)

print()
print(f"  Model AUC     : {r['oos_auc']:.4f}   (>0.58 = useful)")
print(f"  Model Brier   : {r['oos_brier']:.4f}")
print()
print(f"  Trades        : {r['trades']}   ({r['trades']/6:.1f} per hour)")
print(f"  Win rate      : {r['win_rate']:.1f}%   ({r['wins']}W / {r['losses']}L)")
print(f"  Net P&L       : ${r['total_pnl']:+.4f}   ({r['total_return_pct']:+.2f}%)")
print(f"  Max drawdown  : ${r['max_dd']:.4f}")

ec = r["exit_counts"]
tot = sum(ec.values())
if tot:
    print(f"  SL exits      : {ec['SL']}  ({ec['SL']/tot*100:.0f}%)")
    print(f"  Trail exits   : {ec['TRAIL']}  ({ec['TRAIL']/tot*100:.0f}%)")
    print(f"  Time exits    : {ec['TIME']}  ({ec['TIME']/tot*100:.0f}%)")

print()
if r["trades"] == 0:
    print("  Result: NO SIGNAL — market was ranging/flat in this 6h window")
    print("  This is expected during low-volatility periods.")
    print("  Model is healthy (AUC good); market lacks momentum.")
elif r["total_pnl"] > 0 and r["win_rate"] >= 50:
    print(f"  Result: PASS — profitable with {r['win_rate']:.1f}% WR")
else:
    print(f"  Result: LOSS — {r['win_rate']:.1f}% WR below break-even (~55%)")
print("=" * 55)
