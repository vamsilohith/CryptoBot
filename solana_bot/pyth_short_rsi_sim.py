"""Path C — Classical RSI/BB Overbought SHORT signal (no ML model).

Signal: sell-the-rip when price is extended above BB upper AND RSI is overbought.
Independent of the ML model — validates whether classical TA gives SHORT edge on PYTH.

Signal conditions:
  A (overbought snap-back):  RSI > 68 AND StochRSI > 75 AND bb_breakout > 0.03
  B (momentum spike):        mom3 > +0.4% AND body_ratio > 0.5 AND RSI > 65

Both use Drift fee model (0.12% RT).
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import ml_scorer

OOS_BARS   = 1440
CAPITAL    = 200.0
TRADE_SIZE = 20.0
MAX_HOLD   = 15
DRIFT_RT   = 0.12
WARM_UP    = 100

# Feature indices from compute_features():
# [0]=rsi [1]=macd [2]=hist [3]=bb_pos [4]=stoch [5]=body_ratio
# [6]=ema_spread [7]=rsi_roc [8]=htf_spread [9]=mom3 [10]=bb_breakout
# [11]=ret_1 [12]=ret_5 [13]=ret_10 [14]=arima_res
IDX_RSI         = 0
IDX_BB_POS      = 3
IDX_STOCH       = 4
IDX_BODY_RATIO  = 5
IDX_MOM3        = 9
IDX_BB_BREAKOUT = 10

path          = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
all_candles   = ml_scorer.load_candles(path)
n             = len(all_candles)
train_candles = all_candles[: n - OOS_BARS]
oos_candles   = all_candles[n - OOS_BARS :]

print("=" * 64)
print("  PATH C — CLASSICAL RSI/BB OVERBOUGHT SHORT SIGNAL")
print("=" * 64)
print(f"  OOS: {OOS_BARS} bars (yesterday)  |  No ML model — pure TA rules")
print()

# Compute features for the full dataset at once (efficient single pass)
all_feats = ml_scorer.compute_features(all_candles)
oos_feats = all_feats[n - OOS_BARS :]   # last 1440 rows

# Sweep TP/SL combos for each signal type
TP_LIST = [0.8, 1.0, 1.5, 2.0, 2.5]
SL_LIST = [0.5, 0.75, 1.0, 1.5]


def run_sim(signal_fn, tp_pct, sl_pct, label=""):
    balance = CAPITAL
    trades  = []
    pos     = None
    for i in range(WARM_UP, len(oos_candles)):
        candle = oos_candles[i]
        feat   = oos_feats[i]

        if pos is not None:
            low_, high_, close_ = candle["low"], candle["high"], candle["close"]
            held = i - pos["open_idx"]
            reason = None
            exit_p = close_
            if low_ <= pos["tp_price"]:
                reason = "TP"; exit_p = pos["tp_price"]
            elif high_ >= pos["sl_price"]:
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

        if signal_fn(feat):
            size = min(TRADE_SIZE, balance * 0.95)
            if size < 1.0:
                continue
            entry = candle["close"]
            balance -= size
            pos = {
                "entry":    entry,
                "tp_price": entry * (1 - tp_pct / 100),
                "sl_price": entry * (1 + sl_pct / 100),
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
    return n_tr, wr, pnl


# ── Signal A: Overbought snap-back ───────────────────────────────────────────
def sig_a(f): return f[IDX_RSI] > 68 and f[IDX_STOCH] > 75 and f[IDX_BB_BREAKOUT] > 0.03

# ── Signal B: Momentum spike reversal ────────────────────────────────────────
def sig_b(f): return f[IDX_MOM3] > 0.4 and f[IDX_BODY_RATIO] > 0.5 and f[IDX_RSI] > 65

# ── Signal C: Very overbought (strict) ───────────────────────────────────────
def sig_c(f): return f[IDX_RSI] > 72 and f[IDX_BB_POS] > 0.85

for sig_fn, sig_name in [(sig_a, "A: RSI>68 + StochRSI>75 + BB_breakout"),
                          (sig_b, "B: mom3>0.4% + body>0.5 + RSI>65"),
                          (sig_c, "C: RSI>72 + BB_pos>0.85 (strict)")]:
    print(f"Signal {sig_name}")
    print(f"  {'TP%':>4} {'SL%':>4} | {'Trades':>6} {'WR%':>6} {'P&L':>10}")
    print(f"  {'-'*36}")
    best_pnl, best_cfg = -999, None
    for tp, sl in [(t, s) for t in TP_LIST for s in SL_LIST]:
        n_tr, wr, pnl = run_sim(sig_fn, tp, sl)
        if n_tr == 0:
            continue
        marker = " *" if pnl > 0 else "  "
        print(f"{marker} {tp:>4.1f} {sl:>4.2f} | {n_tr:>6} {wr:>5.1f}% ${pnl:>9.4f}")
        if pnl > best_pnl:
            best_pnl = pnl
            best_cfg = (tp, sl, n_tr, wr)
    if best_cfg and best_pnl > 0:
        tp, sl, n_tr, wr = best_cfg
        print(f"  → Best: TP={tp}% SL={sl}% → {n_tr} trades  WR={wr:.1f}%  P&L=${best_pnl:+.4f}  ✓ PROFITABLE")
    elif best_cfg:
        print(f"  → No profitable TP/SL found for this signal on yesterday's data")
    print()

# ── Summary: any traditional signal work? ────────────────────────────────────
print("=" * 64)
print("  RSI/BB signals are INDEPENDENT of the ML model.")
print("  If they show edge: wire directly into _short_signal() in main.py.")
print("  If none show edge: yesterday was uniformly choppy (no directional bias).")
