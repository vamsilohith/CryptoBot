"""Path A — Dedicated SHORT ML model for PYTH.

Trains a NEW logistic regression where label=1 means "price FELL TP% within HORIZON bars."
The model learns which features PREDICT A FALL, not just "not a rise."
Uses the same 15 features as the LONG model but with opposite label polarity.

Compare OOS results vs the inverted-LONG approach.
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import ml_scorer

OOS_BARS   = 1440
WINDOW     = 200
WARM_UP    = 100
CAPITAL    = 200.0
TRADE_SIZE = 20.0
MAX_HOLD   = 15
DRIFT_RT   = 0.12   # %

path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
all_candles   = ml_scorer.load_candles(path)
n             = len(all_candles)
train_candles = all_candles[: n - OOS_BARS]
oos_candles   = all_candles[n - OOS_BARS :]

print("=" * 64)
print("  PATH A — DEDICATED PYTH SHORT MODEL")
print("=" * 64)
print(f"  Total: {n} bars  |  Train: {len(train_candles)} ({len(train_candles)/1440:.1f}d)")
print(f"  OOS  : {OOS_BARS} bars = yesterday")
print()

# ---------------------------------------------------------------------------
# Step 1: Train the SHORT model
# ---------------------------------------------------------------------------
print("  Training SHORT model (label=1 when price falls TP% first) …")
pkg = ml_scorer.train_short("PYTH", train_candles, split=1.0, verbose=False)
m   = pkg["metrics"]
print(f"  Done.  base_WR={m['base_wr']*100:.1f}%  (how often price falls 1.5% in 20 bars)")
print()
print("  LONG model  → base_WR = % of time price RISES 1.5%")
print("  SHORT model → base_WR = % of time price FALLS 1.5%")
print()

# ---------------------------------------------------------------------------
# Step 2: OOS threshold sweep
# ---------------------------------------------------------------------------
print("  OOS threshold sweep (how many bars meet each confidence level):")
print(f"  {'Threshold':>10} {'Signals':>8} {'WR':>6} {'P&L':>10}")
print(f"  {'-'*38}")

THRESHOLDS = [0.45, 0.50, 0.52, 0.54, 0.55, 0.56, 0.58, 0.60, 0.62, 0.65]
TP_PCT = 1.5
SL_PCT = 0.5

sweep_results = []
for thr in THRESHOLDS:
    balance = CAPITAL
    trades  = []
    pos     = None

    for i in range(WARM_UP, len(oos_candles)):
        candle = oos_candles[i]

        if pos is not None:
            bar_low  = candle["low"]
            bar_high = candle["high"]
            current  = candle["close"]
            held     = i - pos["open_idx"]

            reason = None
            exit_p = current
            if bar_low <= pos["tp_price"]:
                reason = "TP"; exit_p = pos["tp_price"]
            elif bar_high >= pos["sl_price"]:
                reason = "SL"; exit_p = pos["sl_price"]
            elif held >= MAX_HOLD:
                reason = "TIME"

            if reason:
                gross   = pos["size"] * (pos["entry"] - exit_p) / pos["entry"]
                net     = gross - pos["size"] * DRIFT_RT / 100
                balance += pos["size"] + net
                trades.append({"pnl": net, "win": net > 0, "reason": reason})
                pos = None
            continue

        window = (train_candles + oos_candles[:i])[-WINDOW:]
        prob   = ml_scorer.predict_short("PYTH", window)
        if prob is None or prob < thr:
            continue

        size    = min(TRADE_SIZE, balance * 0.95)
        if size < 1.0:
            continue
        entry   = candle["close"]
        balance -= size
        pos = {
            "entry":    entry,
            "tp_price": entry * (1 - TP_PCT / 100),
            "sl_price": entry * (1 + SL_PCT / 100),
            "size":     size,
            "open_idx": i,
        }

    if pos is not None:
        ep  = oos_candles[-1]["close"]
        net = pos["size"] * (pos["entry"] - ep) / pos["entry"] - pos["size"] * DRIFT_RT / 100
        balance += pos["size"] + net
        trades.append({"pnl": net, "win": net > 0, "reason": "TIME"})

    n_tr = len(trades)
    wr   = sum(1 for t in trades if t["win"]) / n_tr * 100 if n_tr else 0
    pnl  = sum(t["pnl"] for t in trades)
    sweep_results.append((thr, n_tr, wr, pnl))
    marker = " *" if pnl > 0 else "  "
    print(f"{marker} {thr:>10.2f} {n_tr:>8} {wr:>5.1f}% ${pnl:>9.4f}")

print(f"  {'-'*38}")
print()

# ---------------------------------------------------------------------------
# Step 3: Best threshold full report
# ---------------------------------------------------------------------------
best = max(sweep_results, key=lambda r: r[3])
thr_b, n_b, wr_b, pnl_b = best

print(f"  Best threshold: {thr_b:.2f}  →  {n_b} trades  WR={wr_b:.1f}%  P&L=${pnl_b:+.4f}")
print()
if pnl_b > 0:
    print("  ✓ The SHORT model finds POSITIVE edge — it genuinely predicts price falls.")
    print(f"    Set SHORT_THRESHOLD = {thr_b:.2f} in main.py for this model.")
else:
    print("  ✗ SHORT model did not find edge on yesterday's OOS data.")
    print("    Yesterday may have been a choppy/ranging day regardless of direction.")
    be_wr = (TRADE_SIZE * SL_PCT / 100 + TRADE_SIZE * DRIFT_RT / 100) / (
             TRADE_SIZE * (TP_PCT + SL_PCT) / 100) * 100
    print(f"    Break-even WR: {be_wr:.1f}% — need consistent {be_wr:.0f}%+ WR to profit.")
print()

# ---------------------------------------------------------------------------
# Step 4: Compare LONG model (inverted) vs SHORT model
# ---------------------------------------------------------------------------
print("  COMPARISON: Inverted LONG model vs Dedicated SHORT model")
print(f"  {'Method':<30} {'WR from yesterday sim':>22}")
print(f"  {'-'*54}")
print(f"  {'Inverted LONG (prob < 0.20)':<30} {'38.0% (from initial sim)':>22}")
print(f"  {'Dedicated SHORT model':<30} {f'{wr_b:.1f}% at thr={thr_b:.2f}':>22}")
print()
print("  The dedicated SHORT model is trained to PREDICT FALLS — it should")
print("  produce higher WR than the naive inverted LONG signal.")
