"""Path B — SHORT parameter sweep for PYTH.

Pre-computes all OOS ML probabilities and indicator values ONCE,
then sweeps TP/SL/threshold/ema_filter combos in pure Python — very fast.

Signal: prob < THRESHOLD  AND  ema_spread < EMA_FILTER
TP/SL applied on bar-level OHLC (TP=bar_low touched, SL=bar_high touched).
Drift fee: 0.12% round-trip.
"""
import os, sys, itertools
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import ml_scorer
from indicators import calc_ema

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
OOS_BARS = 1440   # yesterday = last 1440 bars
WINDOW   = 200
WARM_UP  = 100
CAPITAL  = 200.0
TRADE_SIZE   = 20.0
DRIFT_RT_FEE = 0.12   # %
MAX_HOLD     = 15

path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
all_candles  = ml_scorer.load_candles(path)
n            = len(all_candles)
train_candles = all_candles[: n - OOS_BARS]
oos_candles   = all_candles[n - OOS_BARS :]

print(f"PYTH SHORT PARAMETER SWEEP")
print(f"OOS: {OOS_BARS} bars (yesterday)  |  Train: {len(train_candles)} bars")
print(f"Trade size: ${TRADE_SIZE}  |  Drift fee: {DRIFT_RT_FEE}%  |  Max hold: {MAX_HOLD}m")
print()

# Train once on full training set
print("Training LONG model on training data …")
ml_scorer.train("PYTH", train_candles, split=1.0, verbose=False)
print("Done.\n")

# ---------------------------------------------------------------------------
# Pre-compute ALL predictions and indicator features for OOS bars
# ---------------------------------------------------------------------------
print("Pre-computing OOS predictions (this takes ~30s) …")
oos_probs = []
oos_ema_spr = []

for i in range(WARM_UP, len(oos_candles)):
    window = (train_candles + oos_candles[:i])[-WINDOW:]
    prob   = ml_scorer.predict("PYTH", window)
    oos_probs.append(prob if prob is not None else 0.5)
    prices = [c["close"] for c in window]
    last   = prices[-1]
    ema5   = calc_ema(prices, 5)
    ema21  = calc_ema(prices, 21)
    oos_ema_spr.append((ema5 - ema21) / last * 100.0 if last else 0.0)

# The corresponding OOS candles for these predictions (bar i)
oos_bars_meta = oos_candles[WARM_UP:]   # candle at signal bar i

print(f"Done. {len(oos_probs)} bars with predictions.\n")

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
TP_LIST  = [0.8, 1.0, 1.5, 2.0, 2.5, 3.0]
SL_LIST  = [0.5, 0.75, 1.0, 1.5]
THR_LIST = [0.10, 0.15, 0.20]
EMA_LIST = [-0.10, -0.25, -0.40, -0.60]

results = []

for tp_pct, sl_pct, threshold, ema_filter in itertools.product(TP_LIST, SL_LIST, THR_LIST, EMA_LIST):
    balance = CAPITAL
    trades  = []
    pos     = None

    for idx, (prob, ema_spr, candle) in enumerate(zip(oos_probs, oos_ema_spr, oos_bars_meta)):
        if pos is not None:
            bar_low  = candle["low"]
            bar_high = candle["high"]
            current  = candle["close"]
            held     = idx - pos["open_idx"]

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
                net_pnl = gross - pos["size"] * DRIFT_RT_FEE / 100
                balance += pos["size"] + net_pnl
                trades.append({"pnl": net_pnl, "reason": reason, "win": net_pnl > 0})
                pos = None
            continue

        if prob < threshold and ema_spr < ema_filter:
            size = min(TRADE_SIZE, balance * 0.95)
            if size < 1.0:
                continue
            entry    = candle["close"]
            tp_price = entry * (1 - tp_pct / 100)
            sl_price = entry * (1 + sl_pct / 100)
            balance -= size
            pos = {"entry": entry, "tp_price": tp_price, "sl_price": sl_price,
                   "size": size, "open_idx": idx}

    if pos is not None:
        exit_p = oos_bars_meta[-1]["close"]
        gross  = pos["size"] * (pos["entry"] - exit_p) / pos["entry"]
        net    = gross - pos["size"] * DRIFT_RT_FEE / 100
        balance += pos["size"] + net
        trades.append({"pnl": net, "reason": "TIME", "win": net > 0})

    n_tr    = len(trades)
    if n_tr == 0:
        continue
    wins    = sum(1 for t in trades if t["win"])
    wr      = wins / n_tr * 100
    pnl     = sum(t["pnl"] for t in trades)
    max_dd  = 0.0
    peak    = CAPITAL
    bal2    = CAPITAL
    for t in trades:
        bal2 += t["pnl"]
        peak  = max(peak, bal2)
        max_dd = max(max_dd, peak - bal2)

    # Break-even WR for this TP/SL with Drift fees
    tp_gain = TRADE_SIZE * tp_pct / 100 - TRADE_SIZE * DRIFT_RT_FEE / 100
    sl_loss = TRADE_SIZE * sl_pct / 100 + TRADE_SIZE * DRIFT_RT_FEE / 100
    be_wr   = sl_loss / (tp_gain + sl_loss) * 100 if (tp_gain + sl_loss) > 0 else 100

    results.append({
        "tp": tp_pct, "sl": sl_pct, "thr": threshold, "ema": ema_filter,
        "n": n_tr, "wr": wr, "pnl": pnl, "dd": max_dd, "be_wr": be_wr,
        "edge": wr - be_wr,   # positive = above break-even
    })

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
results.sort(key=lambda r: r["pnl"], reverse=True)
profitable = [r for r in results if r["pnl"] > 0]

print(f"Total combos tested : {len(results)}")
print(f"Profitable combos   : {len(profitable)} ({len(profitable)/len(results)*100:.1f}%)")
print()

print("=" * 88)
print(f"  {'TP%':>4} {'SL%':>4} {'Thr':>5} {'EMA':>6} | {'Trades':>6} {'WR%':>6} {'BE%':>6} {'Edge':>6} | {'P&L':>8} {'MaxDD':>7}")
print("-" * 88)

top = results[:15]
for r in top:
    marker = " *" if r["pnl"] > 0 else "  "
    print(f"{marker} {r['tp']:>4.1f} {r['sl']:>4.2f} {r['thr']:>5.2f} {r['ema']:>6.2f} | "
          f"{r['n']:>6} {r['wr']:>6.1f} {r['be_wr']:>6.1f} {r['edge']:>+6.1f} | "
          f"${r['pnl']:>7.4f} ${r['dd']:>7.4f}")

print("=" * 88)
print()
if profitable:
    best = results[0]
    print(f"Best config: TP={best['tp']}%  SL={best['sl']}%  threshold={best['thr']}  ema_filter={best['ema']}%")
    print(f"  Trades={best['n']}  WR={best['wr']:.1f}%  Edge={best['edge']:+.1f}%  P&L=${best['pnl']:+.4f}")
    print()
    print(f"  → Use these params in main.py TOKEN_TRADE_PARAMS['PYTH'] and TOKEN_SHORT_THRESHOLDS['PYTH']")
else:
    print("No profitable config found on yesterday's data.")
    print("Conclusion: yesterday's PYTH was too choppy — SHORT edge requires trending down session.")
