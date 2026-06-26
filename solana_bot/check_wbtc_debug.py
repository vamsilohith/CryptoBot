"""Debug: compare manual prob computation vs backtest loop for WBTC max_high."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_backtest, ml_scorer
from ml_backtest import TOKEN_THRESHOLDS, TOKEN_TRADE_PARAMS, TRAIL_PCT
from ml_scorer import FEAT_NAMES, WARM_UP
import config

# Set max_high config on ml_scorer
ml_scorer.TOKEN_TRAIN_CONFIGS["WBTC"] = {
    "label_mode": "max_high", "tp_label_pct": 0.8, "horizon": 60
}

path = os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv")
candles = ml_scorer.load_candles(path)
n_total = len(candles)
n_train = int(n_total * 0.70)

print(f"Training on {n_train} bars...")
pkg = ml_scorer.train("WBTC", candles[:n_train], split=0.90, verbose=False)
m = pkg["metrics"]
print(f"AUC={m['auc']:.4f}  base_WR={m['base_wr']*100:.1f}%")
print(f"Platt a={pkg['platt_a']:.4f}  b={pkg['platt_b']:.4f}")

X_all = ml_scorer.compute_features(candles)
mu  = np.array(pkg["mu"])
sig = np.array(pkg["sig"])
w   = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]

def _prob(i):
    x    = (X_all[i] - mu) / sig
    raw  = ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w)]))[0]
    logit = math.log(float(raw) / (1.0 - float(raw) + 1e-10))
    return float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])

# Manual scan — what does the backtest loop see?
probs_oos = [_prob(i) for i in range(n_train, n_total)]
probs_arr = np.array(probs_oos)
print(f"\nManual prob scan (n={len(probs_arr)}):")
print(f"  max={probs_arr.max():.4f}  mean={probs_arr.mean():.4f}")
print(f"  bars > 0.50: {(probs_arr > 0.50).sum()}")
print(f"  bars > 0.55: {(probs_arr > 0.55).sum()}")

# Check the top 5 probability bars and whether they would actually be viable entries
top_idxs = np.argsort(probs_arr)[-5:][::-1]
print(f"\nTop 5 probability bars (relative to n_train={n_train}):")
for rel_idx in top_idxs:
    abs_idx = n_train + rel_idx
    p = probs_arr[rel_idx]
    bar = candles[abs_idx]
    print(f"  bar[{abs_idx}] prob={p:.4f}  close={bar['close']:.2f}  i>WARM_UP={abs_idx>=WARM_UP}")

# Now simulate the actual backtest loop logic for JUST entries
ml_backtest.TOKEN_THRESHOLDS["WBTC"] = 0.50
_tparams = TOKEN_TRADE_PARAMS.get("WBTC", {})
_max_hold = _tparams.get("max_hold", config.MAX_HOLD_MINUTES)
min_prob = 0.50

entries = 0
for i in range(n_train, n_total):
    p_win = _prob(i)
    if p_win > min_prob:
        entries += 1
        if entries <= 3:
            print(f"  Entry at bar {i}: p_win={p_win:.4f}  close={candles[i]['close']:.2f}")

print(f"\nTotal entry signals at threshold 0.50: {entries}")
print(f"OOS days: {(n_total - n_train)/1440:.1f}")
