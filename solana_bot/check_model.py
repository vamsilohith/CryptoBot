import json, os, math, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer, fetch_history

with open(os.path.join(ml_scorer.WEIGHTS_DIR, "PYTH_lr_weights.json")) as f:
    p = json.load(f)
m = p["metrics"]
print(f"feat_version : {p.get('feat_version', 'MISSING -- OLD WEIGHTS')}")
print(f"AUC          : {m['auc']:.4f}")
print(f"base_WR      : {m['base_wr']*100:.1f}%")
print(f"platt_a/b    : {p['platt_a']:.4f} / {p['platt_b']:.4f}")
print()

# Current live prob using fresh bars
POOL = "9n3dSLrERZQp95dHXywft7xV8D8xnGFLaUHtEhQVaXaC"
print("Fetching fresh 200 bars ...")
try:
    raw = fetch_history.fetch_symbol("PYTH", POOL, days=1)
    def r2d(r): return {"open": float(r[1]), "high": float(r[2]), "low": float(r[3]), "close": float(r[4]), "volume": float(r[5])}
    candles = [r2d(r) for r in raw[-200:]]
except Exception as e:
    print(f"Fetch failed: {e}")
    path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
    candles = list(reversed(ml_scorer.load_candles(path)[:200]))

print(f"Price range: {min(c['close'] for c in candles):.6f} - {max(c['close'] for c in candles):.6f}")
print(f"Last close : {candles[-1]['close']:.6f}")
print()

prob = ml_scorer.predict("PYTH", candles)
print(f"Current prob : {prob:.4f}  (threshold=0.50)")

# Show last 20 bars' probs
pkg = ml_scorer.load_weights("PYTH")
mu = np.array(pkg["mu"]); sig = np.array(pkg["sig"]); w = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]
X = ml_scorer.compute_features(candles)
print()
print("Last 20 bars:")
for i in range(max(0, len(candles)-20), len(candles)):
    x = (X[i] - mu) / sig
    raw = ml_scorer._sigmoid(np.dot(np.concatenate([[1.0], x]), w))
    logit = math.log(float(raw)/(1-float(raw)+1e-10))
    pr = float(ml_scorer._sigmoid(np.array([pa*logit+pb]))[0])
    flag = " <-- SIGNAL" if pr >= 0.50 else ""
    print(f"  [{i}] close={candles[i]['close']:.6f}  prob={pr:.4f}{flag}")
