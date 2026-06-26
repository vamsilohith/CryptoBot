"""PYTH threshold sweep + probability distribution on 21-day dataset."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_backtest, ml_scorer

path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
candles = ml_scorer.load_candles(path)
n_total = len(candles)
n_train = int(n_total * 0.70)
oos_days = (n_total - n_train) / 1440

print(f"PYTH 21-DAY BACKTEST — threshold sweep")
print(f"Total: {n_total} bars  |  Train: {n_train} ({n_train/1440:.1f}d)  |  OOS: {n_total-n_train} ({oos_days:.1f}d)")
print()

# Train once
pkg = ml_scorer.train("PYTH", candles[:n_train], split=0.90, verbose=False)
m = pkg["metrics"]
print(f"Train: AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  base_WR={m['base_wr']*100:.1f}%")

# OOS probability distribution
X_all = ml_scorer.compute_features(candles)
mu_v  = np.array(pkg["mu"])
sig_v = np.array(pkg["sig"])
w_v   = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]

probs = []
for i in range(n_train, n_total):
    x   = (X_all[i] - mu_v) / sig_v
    raw = ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w_v)]))[0]
    logit = math.log(float(raw) / (1.0 - float(raw) + 1e-10))
    probs.append(float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0]))

probs = np.array(probs)
print(f"OOS prob: min={probs.min():.4f}  mean={probs.mean():.4f}  "
      f"p90={np.percentile(probs,90):.4f}  p95={np.percentile(probs,95):.4f}  max={probs.max():.4f}")
print()

# Threshold sweep
print(f"{'Thresh':>6} | {'Trades':>6} | {'WR%':>6} | {'Net PnL':>9} | {'Ret%':>7} | {'/day':>5}")
print("-" * 55)
for t in [0.50, 0.52, 0.54, 0.55, 0.56, 0.58, 0.60, 0.62]:
    ml_backtest.TOKEN_THRESHOLDS["PYTH"] = t
    r = ml_backtest._run_symbol("PYTH", candles, 200.0, 25.0)
    per_day = r["trades"] / oos_days if oos_days else 0
    ec = r["exit_counts"]
    print(f"  {t:.2f}  | {r['trades']:6d} | {r['win_rate']:5.1f}% | ${r['total_pnl']:8.2f}  | "
          f"{r['total_return_pct']:6.2f}%  | {per_day:4.1f}  "
          f"SL={ec['SL']} TR={ec['TRAIL']} TI={ec['TIME']}")
