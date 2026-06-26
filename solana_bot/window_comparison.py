"""
Window comparison: does training on more data improve OOS results?
Tests training windows of 1d, 3d, 7d, 15d against a fixed OOS test period.
"""
import csv, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ml_scorer

SYMBOL     = "PYTH"
TP_PCT     = 1.5 / 100
SL_PCT     = 0.5 / 100
TRAIL_PCT  = 0.3 / 100
MAX_HOLD   = 15
FEE_RT     = 0.5 / 100
CAPITAL    = 224.0
TRADE_PCT  = 0.09
THRESHOLD  = 0.62
OOS_SIZE   = 500

# ── Load candles ────────────────────────────────────────────────────────────────
data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{SYMBOL}_1m.csv")
candles = []
with open(data_path, newline="") as f:
    for row in csv.DictReader(f):
        c = float(row["close"])
        candles.append({
            "open":   float(row.get("open",   c)),
            "high":   float(row.get("high",   c)),
            "low":    float(row.get("low",    c)),
            "close":  c,
            "volume": float(row.get("volume", 0)),
        })

total_bars = len(candles)
print(f"Total bars: {total_bars} ({total_bars/1440:.1f}d)  |  OOS: {OOS_SIZE} bars ({OOS_SIZE/60:.1f}h)")

if total_bars < OOS_SIZE + ml_scorer.WARM_UP + 50:
    print("ERROR: not enough data even for smallest window. Fetch more history.")
    sys.exit(1)

oos_bars  = candles[-OOS_SIZE:]
train_end = len(candles) - OOS_SIZE   # index of first OOS bar

WINDOWS = [
    ("1d",  1 * 1440),
    ("3d",  3 * 1440),
    ("7d",  7 * 1440),
    ("15d", 15 * 1440),
]

print(f"\n{'Window':<8} {'Train bars':<12} {'AUC':<8} {'base_WR':<10} {'Trades':<8} {'WR%':<8} {'PnL':>10}")
print("-" * 68)

for label, n_bars in WINDOWS:
    train_start  = max(0, train_end - n_bars)
    train_candles = candles[train_start:train_end]

    min_required = ml_scorer.WARM_UP + 50
    if len(train_candles) < min_required:
        print(f"{label:<8} {'not enough data (need ' + str(min_required) + ' bars)'}")
        continue

    # Train
    pkg = ml_scorer.train(SYMBOL, train_candles, verbose=False)
    mu  = np.array(pkg["mu"])
    sig = np.array(pkg["sig"])
    w   = np.array(pkg["w"])
    pa  = pkg["platt_a"]
    pb  = pkg["platt_b"]
    m   = pkg.get("metrics", {})

    # Compute features over train + OOS combined so warm-up state carries through
    all_for_features = train_candles + oos_bars
    X_all = ml_scorer.compute_features(all_for_features)

    def _prob(i: int) -> float:
        """Calibrated P(win) for index i in all_for_features."""
        x    = (X_all[i] - mu) / sig
        raw  = float(ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w)]))[0])
        raw  = max(raw, 1e-10)
        raw  = min(raw, 1.0 - 1e-10)
        logit = math.log(raw / (1.0 - raw))
        return float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])

    offset = len(train_candles)   # oos_bars[k] = all_for_features[offset + k]

    # ── Simulate OOS ────────────────────────────────────────────────────────────
    balance = CAPITAL
    trades  = []
    i = 0
    while i < len(oos_bars):
        fi = offset + i
        if fi < ml_scorer.WARM_UP:
            i += 1
            continue
        prob = _prob(fi)
        if prob < THRESHOLD:
            i += 1
            continue

        entry      = oos_bars[i]["close"] * 1.001   # slippage
        size       = max(balance * TRADE_PCT, 5.0)
        tp_price   = entry * (1 + TP_PCT)
        sl_price   = entry * (1 - SL_PCT)
        hw         = entry
        trail_active = False
        exit_price   = None
        exit_reason  = None
        hold         = 0

        for j in range(i + 1, min(i + MAX_HOLD + 1, len(oos_bars))):
            fc    = oos_bars[j]["close"]
            hold += 1
            if fc <= sl_price:
                exit_price  = sl_price
                exit_reason = "SL"
                break
            if fc >= tp_price and not trail_active:
                trail_active = True
            if trail_active:
                if fc > hw:
                    hw = fc
                if fc <= hw * (1 - TRAIL_PCT):
                    exit_price  = hw * (1 - TRAIL_PCT)
                    exit_reason = "TRAIL"
                    break

        if exit_reason is None:
            last_j      = min(i + MAX_HOLD, len(oos_bars) - 1)
            exit_price  = oos_bars[last_j]["close"]
            exit_reason = "TIME"
            hold        = last_j - i

        tokens  = size / entry
        net_pnl = tokens * exit_price - size - size * FEE_RT
        balance += net_pnl
        trades.append({"win": net_pnl > 0, "net_pnl": net_pnl, "reason": exit_reason})
        i += hold + 1

    n   = len(trades)
    wr  = sum(1 for t in trades if t["win"]) / max(n, 1) * 100
    pnl = sum(t["net_pnl"] for t in trades)

    print(f"{label:<8} {len(train_candles):<12} {m.get('auc', 0):.3f}   "
          f"{m.get('base_wr', 0)*100:.1f}%      {n:<8} {wr:<8.1f} ${pnl:>+.2f}")

print()
print("Notes:")
print("  AUC  > 0.60  = model ranks wins above losses on its own held-out test set")
print("  base_WR      = fraction of labeled bars where y=1 (train set base rate)")
print("  Trades/WR%   = OOS simulation results (fixed 500-bar window for all)")
print("  PnL          = net profit on $20.16 (9% of $224 capital) per trade")
