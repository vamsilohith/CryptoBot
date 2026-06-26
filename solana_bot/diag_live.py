# -*- coding: utf-8 -*-
"""Live model diagnostic — shows feature values and per-feature logit contributions.

Fetches fresh PYTH bars from GeckoTerminal, runs the saved model weights
bar-by-bar, and prints the last 30 bars with probability + top contributors.
"""
import os, sys, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer, fetch_history

SYMBOL = "PYTH"
POOL   = "9n3dSLrERZQp95dHXywft7xV8D8xnGFLaUHtEhQVaXaC"
BARS   = 400   # fetch 400 bars so htf_spread has 26+ HTF updates (much better convergence)

print("Fetching 400 fresh PYTH bars from GeckoTerminal …")
try:
    raw = fetch_history.fetch_symbol(SYMBOL, POOL, days=1)   # 1440 bars
    # raw is oldest-first list of [ts, open, high, low, close, volume]
    def _row_to_dict(r):
        return {"open": float(r[1]), "high": float(r[2]),
                "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])}
    all_dicts = [_row_to_dict(r) for r in raw]
    candles = all_dicts[-400:] if len(all_dicts) >= 400 else all_dicts
    print(f"  Got {len(raw)} bars, using last {len(candles)}")
except Exception as e:
    print(f"  Fetch failed ({e}), falling back to CSV")
    path = os.path.join(ml_scorer.DATA_DIR, f"{SYMBOL}_1m.csv")
    all_c = ml_scorer.load_candles(path)
    candles = list(reversed(all_c[:400]))

print(f"  Price range: {min(c['close'] for c in candles):.6f} – {max(c['close'] for c in candles):.6f}")
print()

# Load saved weights
pkg = ml_scorer.load_weights(SYMBOL)
if pkg is None:
    print("No weights found — bot hasn't been trained yet.")
    sys.exit(1)

mu  = np.array(pkg["mu"])
sig = np.array(pkg["sig"])
w   = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]
feat_names = pkg["feat_names"]
m = pkg["metrics"]
print(f"Model: AUC={m['auc']:.4f}  base_WR={m['base_wr']*100:.1f}%  "
      f"platt_a={pa:.3f}  platt_b={pb:.3f}")
print(f"Features: {feat_names}")
print()

# Compute features on the full window
X_all = ml_scorer.compute_features(candles)

# Show last 30 bars
print(f"{'Bar':>4} {'Close':>9} {'Prob':>6} | Top suppressor / booster")
print("-" * 80)

probs = []
for i in range(max(0, len(candles)-30), len(candles)):
    x   = X_all[i]
    x_n = (x - mu) / sig
    raw = ml_scorer._sigmoid(np.dot(np.concatenate([[1.0], x_n]), w))
    logit = math.log(float(raw) / (1.0 - float(raw) + 1e-10))
    prob = float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])
    probs.append(prob)

    # Per-feature logit contributions (excluding bias)
    contribs = [(feat_names[j], w[j+1] * x_n[j]) for j in range(len(feat_names))]
    top_neg = min(contribs, key=lambda t: t[1])
    top_pos = max(contribs, key=lambda t: t[1])

    marker = " <<<" if prob >= 0.50 else ""
    print(f"[{i:3d}] {candles[i]['close']:.6f} {prob:6.4f} | "
          f"v {top_neg[0]}={top_neg[1]:+.3f}  ^ {top_pos[0]}={top_pos[1]:+.3f}{marker}")

print()
print(f"Last 30 bars: min_prob={min(probs):.4f}  max_prob={max(probs):.4f}  "
      f"mean_prob={np.mean(probs):.4f}")
print(f"Bars with prob ≥ 0.50: {sum(1 for p in probs if p >= 0.50)}")
print()

# Feature breakdown for the bar with highest probability
best_i  = max(range(max(0, len(candles)-30), len(candles)), key=lambda i: (
    float(ml_scorer._sigmoid(np.array([pa * math.log(
        float(ml_scorer._sigmoid(np.dot(np.concatenate([[1.0], (X_all[i] - mu)/sig]), w))) /
        (1 - float(ml_scorer._sigmoid(np.dot(np.concatenate([[1.0], (X_all[i] - mu)/sig]), w))) + 1e-10)
    ) * pa + pb]))[0])))

x_b  = X_all[best_i]
x_bn = (x_b - mu) / sig
print(f"Feature breakdown for BEST bar [{best_i}] (close={candles[best_i]['close']:.6f}):")
print(f"  {'Feature':>11} | {'Raw':>10} | {'Mu':>10} | {'Sig':>10} | {'Norm':>8} | {'Weight':>8} | {'Contrib':>8}")
print("  " + "-" * 80)
for j, fname in enumerate(feat_names):
    print(f"  {fname:>11} | {x_b[j]:>10.4f} | {mu[j]:>10.4f} | {sig[j]:>10.4f} | "
          f"{x_bn[j]:>8.3f} | {w[j+1]:>8.4f} | {w[j+1]*x_bn[j]:>8.4f}")
print(f"  {'bias':>11} | {'':>10} | {'':>10} | {'':>10} | {'':>8} | {'':>8} | {w[0]:>8.4f}")
logit_total = w[0] + np.dot(w[1:], x_bn)
raw_total = ml_scorer._sigmoid(np.array([logit_total]))[0]
prob_total = float(ml_scorer._sigmoid(np.array([pa * math.log(float(raw_total)/(1-float(raw_total)+1e-10)) + pb]))[0])
print(f"  {'TOTAL':>11} | logit={logit_total:.4f}  raw={float(raw_total):.4f}  prob={prob_total:.4f}")
print()

# Also show what would NEED to change for prob >= 0.50
print("To reach prob=0.50, logit needs to reach 0.0 (from Platt ≈ 0 since a≈1, b≈0)")
print(f"Current best-bar logit: {logit_total:.4f}  (need {-logit_total:.4f} more)")
print()
print("Biggest suppressors (to flip these, price must change):")
contribs_best = [(feat_names[j], w[j+1] * x_bn[j]) for j in range(len(feat_names))]
contribs_best.sort(key=lambda t: t[1])
for name, val in contribs_best[:4]:
    print(f"  {name}: {val:+.4f}  (flip would add {-2*val:+.4f})")
