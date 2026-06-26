"""Check current PYTH ML probability using live candles from the running feed."""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import ml_scorer

# Load weights (already trained) and compute prob from the latest CSV bars
path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
candles_raw = ml_scorer.load_candles(path)

# CSV is newest-first — take the 200 newest bars and reverse to oldest-first
newest_200 = list(reversed(candles_raw[:200]))

prob = ml_scorer.predict("PYTH", newest_200)
print(f"PYTH current ML prob : {prob:.4f}")
print(f"PYTH threshold       : 0.62")
print(f"Gap to threshold     : {0.62 - prob:+.4f}")
print(f"Signal?              : {'YES - should enter' if prob >= 0.62 else 'NO - ranging/flat market'}")
print()
print(f"Last 5 closes (oldest -> newest):")
for c in newest_200[-5:]:
    print(f"  {c['close']:.6f}")

# Also show what range PYTH has been in
closes = [c["close"] for c in newest_200]
rng = (max(closes) - min(closes)) / min(closes) * 100
print(f"\n200-bar range: {min(closes):.6f} - {max(closes):.6f}  ({rng:.2f}%)")
print(f"Need 1.5% TP hit in 20 bars — range of {rng:.2f}% means signal is {'possible' if rng > 1.0 else 'very unlikely'}")
