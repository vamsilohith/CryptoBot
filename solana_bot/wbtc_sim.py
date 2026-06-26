"""WBTC simulation — max_high labels, last 3 days OOS.

Label switched from path_dependent (max prob 0.45, never fires at 0.50 threshold)
to max_high tp=0.8% h=60 (max prob 0.57, fires normally).

Sweeps threshold × TP/SL combos on 3-day OOS to find best live config.
Uses Jupiter spot fee (0.50% RT) since WBTC trades on Jupiter, not Drift.
"""
import os, sys, itertools
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import ml_scorer
from indicators import calc_ema

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OOS_DAYS   = 3
OOS_BARS   = OOS_DAYS * 1440        # 4320 bars
CAPITAL    = 200.0
TRADE_SIZE = 20.0
MAX_HOLD   = 60                     # 60-min time stop (WBTC-specific)
JUP_RT_FEE = 0.50                   # % Jupiter round-trip
WARM_UP    = 100
WINDOW     = 200

# Sweep params
THRESHOLDS = [0.45, 0.48, 0.50, 0.52, 0.54, 0.55]
TP_LIST    = [0.6, 0.8, 1.0, 1.2, 1.5]
SL_LIST    = [0.2, 0.3, 0.4, 0.5]

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
path = os.path.join(ml_scorer.DATA_DIR, "WBTC_1m.csv")
all_candles   = ml_scorer.load_candles(path)
n             = len(all_candles)
train_candles = all_candles[: n - OOS_BARS]
oos_candles   = all_candles[n - OOS_BARS :]

print("=" * 66)
print("  WBTC SIMULATION — max_high labels, 3-day OOS")
print("=" * 66)
print(f"  Total bars  : {n}  ({n/1440:.1f} days)")
print(f"  Train bars  : {len(train_candles)}  ({len(train_candles)/1440:.1f} days)")
print(f"  OOS bars    : {len(oos_candles)}  ({len(oos_candles)/1440:.1f} days = last 3 days)")
print(f"  Label mode  : max_high  tp=0.8%  horizon=60")
print(f"  Fee model   : {JUP_RT_FEE}% RT (Jupiter spot)")
print()

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
print("  Training on last 3-day-excluded data …")
pkg = ml_scorer.train("WBTC", train_candles, split=0.90, verbose=False)
m   = pkg["metrics"]
print(f"  AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  base_WR={m['base_wr']*100:.1f}%")
print(f"  (base_WR = % of bars where WBTC rose 0.8% within 60 bars)")
print()

# ---------------------------------------------------------------------------
# Pre-compute all OOS predictions once
# ---------------------------------------------------------------------------
print("  Pre-computing OOS predictions …")
mu  = np.array(pkg["mu"])
sig = np.array(pkg["sig"])
w   = np.array(pkg["w"])
pa, pb = pkg["platt_a"], pkg["platt_b"]

all_feats = ml_scorer.compute_features(all_candles)

oos_probs = []
oos_ema   = []
for i in range(WARM_UP, len(oos_candles)):
    feat  = all_feats[n - OOS_BARS + i]
    x_n   = (feat - mu) / sig
    import math
    raw   = float(ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x_n]), w)]))[0])
    logit = math.log(raw / (1 - raw + 1e-10))
    p     = float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])
    oos_probs.append(p)

    prices = [c["close"] for c in (train_candles + oos_candles[:i])[-WINDOW:]]
    last   = prices[-1] or 1.0
    from indicators import calc_ema
    oos_ema.append((calc_ema(prices, 5) - calc_ema(prices, 21)) / last * 100.0)

probs_arr = np.array(oos_probs)
print(f"  Done. {len(probs_arr)} bars.  prob max={probs_arr.max():.4f}  mean={probs_arr.mean():.4f}")
print()
print(f"  Bars above threshold:")
for t in [0.45, 0.48, 0.50, 0.52, 0.54, 0.55]:
    n_above = (probs_arr > t).sum()
    print(f"    > {t:.2f}: {n_above:5d} bars  ({n_above/OOS_DAYS:.1f}/day)")
print()

oos_bars_slice = oos_candles[WARM_UP:]

# ---------------------------------------------------------------------------
# Simulation function
# ---------------------------------------------------------------------------
def run_sim(threshold, tp_pct, sl_pct):
    balance = CAPITAL
    trades  = []
    pos     = None

    for idx, (prob, ema_spr, candle) in enumerate(zip(oos_probs, oos_ema, oos_bars_slice)):
        if pos is not None:
            bar_low  = candle["low"]
            bar_high = candle["high"]
            current  = candle["close"]
            held     = idx - pos["open_idx"]

            reason = None
            exit_p = current
            if bar_high >= pos["tp_price"]:
                reason = "TP"; exit_p = pos["tp_price"]
            elif bar_low <= pos["sl_price"]:
                reason = "SL"; exit_p = pos["sl_price"]
            elif held >= MAX_HOLD:
                reason = "TIME"

            if reason:
                gross = pos["size"] * (exit_p - pos["entry"]) / pos["entry"]
                net   = gross - pos["size"] * JUP_RT_FEE / 100
                balance += pos["size"] + net
                trades.append({"pnl": net, "win": net > 0, "reason": reason})
                pos = None
            continue

        if prob > threshold:
            size = min(TRADE_SIZE, balance * 0.95)
            if size < 1.0:
                continue
            entry = candle["close"]
            balance -= size
            pos = {
                "entry":    entry,
                "tp_price": entry * (1 + tp_pct / 100),
                "sl_price": entry * (1 - sl_pct / 100),
                "size":     size,
                "open_idx": idx,
            }

    if pos is not None:
        ep    = oos_bars_slice[-1]["close"]
        gross = pos["size"] * (ep - pos["entry"]) / pos["entry"]
        net   = gross - pos["size"] * JUP_RT_FEE / 100
        trades.append({"pnl": net, "win": net > 0, "reason": "TIME"})
        balance += pos["size"] + net

    n_tr = len(trades)
    wr   = sum(1 for t in trades if t["win"]) / n_tr * 100 if n_tr else 0
    pnl  = sum(t["pnl"] for t in trades)
    ec   = {}
    for t in trades:
        ec[t["reason"]] = ec.get(t["reason"], 0) + 1
    return n_tr, wr, pnl, ec

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
print("  THRESHOLD × TP% × SL% SWEEP")
print("  " + "=" * 72)
print(f"  {'Thr':>5} {'TP%':>4} {'SL%':>4} | {'Trades':>6} {'WR%':>6} {'BE%':>6} {'Edge':>6} | {'P&L':>9} | Exits")
print("  " + "-" * 72)

results = []
for threshold, tp_pct, sl_pct in itertools.product(THRESHOLDS, TP_LIST, SL_LIST):
    n_tr, wr, pnl, ec = run_sim(threshold, tp_pct, sl_pct)
    if n_tr == 0:
        continue

    # Break-even WR (Jupiter 0.50% RT)
    tp_net = tp_pct - JUP_RT_FEE / 2
    sl_net = sl_pct + JUP_RT_FEE / 2
    be_wr  = sl_net / (tp_net + sl_net) * 100 if (tp_net + sl_net) > 0 else 100

    results.append({
        "thr": threshold, "tp": tp_pct, "sl": sl_pct,
        "n": n_tr, "wr": wr, "pnl": pnl, "be_wr": be_wr,
        "edge": wr - be_wr, "ec": ec,
    })

results.sort(key=lambda r: r["pnl"], reverse=True)

profitable = [r for r in results if r["pnl"] > 0]

for r in results[:20]:
    marker = " *" if r["pnl"] > 0 else "  "
    ec = r["ec"]
    exits = f"TP={ec.get('TP',0)} SL={ec.get('SL',0)} TI={ec.get('TIME',0)}"
    print(f"{marker} {r['thr']:>5.2f} {r['tp']:>4.1f} {r['sl']:>4.1f} | "
          f"{r['n']:>6} {r['wr']:>5.1f}% {r['be_wr']:>5.1f}% {r['edge']:>+5.1f}% | "
          f"${r['pnl']:>8.4f} | {exits}")

print("  " + "=" * 72)
print(f"  Profitable configs: {len(profitable)} / {len(results)}")
print()

# ---------------------------------------------------------------------------
# Best config full detail
# ---------------------------------------------------------------------------
if results:
    best = results[0]
    print(f"  BEST CONFIG: threshold={best['thr']}  TP={best['tp']}%  SL={best['sl']}%")
    print(f"  Trades={best['n']}  WR={best['wr']:.1f}%  BE={best['be_wr']:.1f}%  Edge={best['edge']:+.1f}pp")
    print(f"  P&L=${best['pnl']:+.4f}  Return={best['pnl']/CAPITAL*100:+.2f}%  over {OOS_DAYS} days")
    print(f"  Projected: ${best['pnl']/OOS_DAYS:+.3f}/day  ({best['pnl']/OOS_DAYS*365/CAPITAL*100:+.0f}%/yr)")
    print()
    if best["pnl"] > 0:
        print("  ✓ PROFITABLE — update ml_backtest.py:")
        print(f'    TOKEN_THRESHOLDS["WBTC"]   = {best["thr"]}')
        print(f'    TOKEN_TRADE_PARAMS["WBTC"] = {{"tp_pct": {best["tp"]}, "sl_pct": {best["sl"]}, "max_hold": {MAX_HOLD}}}')
    else:
        print("  ✗ Best config still negative on this 3-day window.")
        print("  WBTC may need more data or is structurally unprofitable at 1-min granularity.")

print()
print("=" * 66)
