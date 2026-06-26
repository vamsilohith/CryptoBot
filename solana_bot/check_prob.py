import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_scorer

all_candles = []
with open(os.path.join(os.path.dirname(__file__), "data", "PYTH_1m.csv"), newline="") as f:
    for row in csv.DictReader(f):
        c = float(row["close"])
        all_candles.append({"open": float(row.get("open", c)), "high": float(row.get("high", c)),
                            "low": float(row.get("low", c)), "close": c, "volume": float(row.get("volume", 0))})

# CSV is newest-first (GeckoTerminal descending order).
# Bootstrap takes newest 100 rows and reverses to oldest-first (matching JupiterFeed ordering).
newest_100_oldest_first = list(reversed(all_candles[:100]))
# Oldest 100 rows (what the old broken bootstrap used)
oldest_100 = all_candles[-100:]

prob_full    = ml_scorer.predict("PYTH", all_candles)
prob_new_100 = ml_scorer.predict("PYTH", newest_100_oldest_first)
prob_old_100 = ml_scorer.predict("PYTH", oldest_100)

print(f"CSV total bars       : {len(all_candles)}")
print(f"Newest bar close     : {all_candles[0]['close']:.6f}  (June 19)")
print(f"Oldest bar close     : {all_candles[-1]['close']:.6f}  (June 16)")
print(f"")
print(f"prob (full CSV)      : {prob_full:.4f}   -- all 5000 bars")
print(f"prob (new bootstrap) : {prob_new_100:.4f}   -- newest 100 bars, oldest-first (WHAT BOT NOW USES)")
print(f"prob (old bootstrap) : {prob_old_100:.4f}   -- oldest 100 bars (old broken code)")
print(f"Threshold            : 0.62")
print(f"Signal (new bot)     : {'ENTER' if prob_new_100 and prob_new_100 >= 0.62 else 'WAIT - below threshold'}")
print(f"")
newest_5 = [round(c['close'], 6) for c in reversed(all_candles[:5])]
print(f"5 newest closes      : {newest_5}")
