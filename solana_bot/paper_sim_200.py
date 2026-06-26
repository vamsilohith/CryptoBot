"""Paper simulation: PYTH 30-day data, $200 capital, threshold 0.54."""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import ml_backtest, ml_scorer

CAPITAL   = 200.0
COMPOUND  = 25.0    # 25% of balance per trade
THRESHOLD = 0.54    # optimal from 30-day sweep (71.9% WR)

path    = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
candles = ml_scorer.load_candles(path)
n       = len(candles)
n_train = int(n * 0.70)
n_oos   = n - n_train
oos_days = n_oos / 1440

print(f"PYTH 30-DAY PAPER SIMULATION")
print(f"Capital: ${CAPITAL:.0f}  |  Compound: {COMPOUND:.0f}%/trade  |  Threshold: {THRESHOLD}")
print(f"Total bars: {n}  |  Train: {n_train} ({n_train/1440:.1f}d)  |  OOS: {n_oos} ({oos_days:.1f}d)")
print()

ml_backtest.TOKEN_THRESHOLDS["PYTH"] = THRESHOLD

r  = ml_backtest._run_symbol("PYTH", candles, CAPITAL, COMPOUND)
ec = r["exit_counts"]
t  = r["trades"]

print()
print("=" * 56)
print(f"  Trades        : {t}  ({t/oos_days:.1f}/day)")
print(f"  Win rate      : {r['win_rate']:.1f}%")
print(f"  Wins / Losses : {r['wins']} / {r['losses']}")
print(f"  Exit reasons  : SL={ec['SL']}  TRAIL={ec['TRAIL']}  TIME={ec['TIME']}")
print()
print(f"  Starting bal  : ${CAPITAL:.2f}")
print(f"  Ending bal    : ${CAPITAL + r['total_pnl']:.4f}")
print(f"  Net P&L       : +${r['total_pnl']:.4f}")
print(f"  Net return    : {r['total_return_pct']:+.2f}%  over {oos_days:.1f} days")
print(f"  Max drawdown  : ${r['max_dd']:.4f}")
if t:
    print(f"  Avg P&L/trade : +${r['total_pnl']/t:.4f}")
print()
print(f"  Daily return  : {r['total_return_pct']/oos_days:+.3f}%/day")
print(f"  Weekly return : {r['total_return_pct']/oos_days*7:+.2f}%/week")
print(f"  Monthly proj  : {r['total_return_pct']/oos_days*30:+.1f}%/month  on $200")
print(f"  Annual proj   : {r['total_return_pct']/oos_days*365:+.0f}%/year  on $200")
print()
print(f"  Model quality : AUC={r['oos_auc']:.4f}  Brier={r['oos_brier']:.4f}")
print("=" * 56)

# Show daily dollar amounts
daily_usd = r["total_pnl"] / oos_days
weekly_usd = daily_usd * 7
monthly_usd = daily_usd * 30
print()
print("Dollar projections (extrapolated from OOS window):")
print(f"  Per day   : ${daily_usd:+.3f}")
print(f"  Per week  : ${weekly_usd:+.2f}")
print(f"  Per month : ${monthly_usd:+.2f}")
print(f"  Per year  : ${daily_usd*365:+.0f}")
print()
print("NOTE: Projections assume same market conditions persist.")
print("      Real P&L will vary with market regime.")
