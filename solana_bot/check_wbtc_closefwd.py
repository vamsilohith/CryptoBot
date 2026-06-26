"""Test close_forward vs max_high labels for WBTC with horizon=60."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer

path = os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv")
candles = ml_scorer.load_candles(path)
n_total = len(candles)
n_train = int(n_total * 0.70)

def test_config(label_mode, tp_pct=None, sl_pct=None, horizon=60, tag=""):
    # Override TOKEN_TRAIN_CONFIGS["WBTC"] temporarily
    cfg = {"label_mode": label_mode, "horizon": horizon}
    if tp_pct:
        cfg["tp_label_pct"] = tp_pct
    if sl_pct:
        cfg["sl_label_pct"] = sl_pct
    ml_scorer.TOKEN_TRAIN_CONFIGS["WBTC"] = cfg

    pkg = ml_scorer.train("WBTC", candles[:n_train], split=0.90, verbose=False)
    m = pkg["metrics"]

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
    per_day_oos = (n_total - n_train) / 1440

    print(f"\n=== {tag} ===")
    print(f"  AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  base_WR={m['base_wr']*100:.1f}%")
    print(f"  prob max={probs.max():.4f}  mean={probs.mean():.4f}  p95={np.percentile(probs,95):.4f}")
    for t in [0.50, 0.55, 0.58, 0.60, 0.62]:
        n = (probs > t).sum()
        print(f"  > {t:.2f}: {n:5d} bars (~{n/per_day_oos:.1f}/day)")

print("Training 21700 bars on 31000-bar WBTC dataset...\n")

# Current (broken) config
ml_scorer.TOKEN_TRAIN_CONFIGS["WBTC"] = {
    "label_mode": "path_dependent", "tp_label_pct": 0.8, "sl_label_pct": 0.3, "horizon": 60
}
pkg0 = ml_scorer.train("WBTC", candles[:n_train], split=0.90, verbose=False)
m0 = pkg0["metrics"]
print(f"[CURRENT] path_dependent tp=0.8 sl=0.3 h=60:  AUC={m0['auc']:.4f}  base_WR={m0['base_wr']*100:.1f}%  (MAX PROB ~0.45)")

# Option A: close_forward, horizon=60
test_config("close_forward", horizon=60,
            tag="close_forward h=60  (did BTC close +0.5% higher in 60 bars?)")

# Option B: max_high, tp=0.8%, horizon=60
test_config("max_high", tp_pct=0.8, horizon=60,
            tag="max_high tp=0.8% h=60  (did high reach +0.8% in 60 bars?)")

# Option C: max_high, tp=1.5%, horizon=60
test_config("max_high", tp_pct=1.5, horizon=60,
            tag="max_high tp=1.5% h=60  (did high reach +1.5% in 60 bars?)")

# Option D: path_dependent, wider TP/SL
test_config("path_dependent", tp_pct=2.0, sl_pct=0.5, horizon=60,
            tag="path_dependent tp=2.0% sl=0.5% h=60")
