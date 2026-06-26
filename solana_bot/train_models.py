"""Train ML models for the 5 active tokens: PYTH, POPCAT, WIF, RAY, JUP.

Uses all available data in data/ — no OOS split (split=1.0) so the model
learns from the full history before going live.
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer

TOKENS = ["PYTH", "POPCAT", "WIF", "RAY", "JUP"]

print("=" * 56)
print("  TRAINING ML MODELS — 5 active tokens")
print("=" * 56)

for sym in TOKENS:
    path = os.path.join(ml_scorer.DATA_DIR, f"{sym}_1m.csv")
    if not os.path.exists(path):
        print(f"  {sym}: no data file — run fetch_history.py first")
        continue
    candles = ml_scorer.load_candles(path)
    print(f"  {sym}: {len(candles)} bars ({len(candles)/1440:.1f}d)  training ...", end=" ", flush=True)
    pkg = ml_scorer.train(sym, candles, split=1.0, verbose=False)
    m   = pkg["metrics"]
    print(f"AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  base_WR={m['base_wr']*100:.1f}%  ✓")

print()
print("  All models saved to data/weights/")
print("  Weights will be loaded automatically by the live bot.")
print("=" * 56)
