import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer

path = os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv")
candles = ml_scorer.load_candles(path)
n_total = len(candles)
n_train = int(n_total * 0.70)

print(f"Training on {n_train} bars, OOS: {n_total - n_train} bars...")
pkg = ml_scorer.train("WBTC", candles[:n_train], split=0.90, verbose=False)
m = pkg["metrics"]
print(f"Train AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  base_WR={m['base_wr']*100:.1f}%")

X_all = ml_scorer.compute_features(candles)
mu  = np.array(pkg["mu"])
sig = np.array(pkg["sig"])
w   = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]

probs = []
for i in range(n_train, n_total):
    x = (X_all[i] - mu) / sig
    raw = ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w)]))[0]
    logit = math.log(float(raw) / (1.0 - float(raw) + 1e-10))
    p = float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])
    probs.append(p)

probs = np.array(probs)
print(f"\nOOS probability distribution (path_dependent labels, base_WR=18%):")
print(f"  min   = {probs.min():.4f}")
print(f"  mean  = {probs.mean():.4f}")
print(f"  p75   = {np.percentile(probs, 75):.4f}")
print(f"  p90   = {np.percentile(probs, 90):.4f}")
print(f"  p95   = {np.percentile(probs, 95):.4f}")
print(f"  max   = {probs.max():.4f}")
print(f"")
print(f"Bars above threshold:")
for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    n = (probs > t).sum()
    pct = n / len(probs) * 100
    print(f"  > {t:.2f}: {n:5d} bars ({pct:.1f}%)")

# Also check break-even win rate
tp, sl, fee = 0.8, 0.3, 0.5
breakeven_wr = (sl + fee/2) / (tp + sl + fee) * 100
print(f"\nBreak-even WR with TP={tp}%, SL={sl}%, fee={fee}%: {breakeven_wr:.1f}%")
print(f"Current base WR: {m['base_wr']*100:.1f}%  --> model needs {breakeven_wr/m['base_wr']/100:.1f}x improvement to be profitable")
