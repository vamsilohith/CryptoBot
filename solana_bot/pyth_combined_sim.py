"""Path D — Combined LONG + SHORT portfolio on PYTH (30 days).

LONG:  threshold=0.54, Jupiter spot, 0.50% RT fee, TP=1.5%, SL=0.5%
SHORT: best config from sweep (or fallback: threshold=0.20 + RSI overbought guard)
       Drift perp, 0.12% RT fee, TP=1.5%, SL=0.75%

Goal: show total signal coverage, trades per day, and combined P&L over 30 days.
      "Dead days" = days with zero LONG and zero SHORT signals.
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import ml_scorer
from indicators import calc_ema

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CAPITAL_LONG   = 200.0   # USD allocated to LONG leg (Jupiter)
CAPITAL_SHORT  = 200.0   # USD allocated to SHORT leg (Drift)
TRADE_SIZE     = 20.0
MAX_HOLD       = 15
WARM_UP        = 100
WINDOW         = 200

# LONG params (tuned threshold from 30-day sweep)
LONG_THRESHOLD = 0.54
LONG_TP_PCT    = 1.5
LONG_SL_PCT    = 0.5
LONG_RT_FEE    = 0.50   # % Jupiter spot round-trip

# SHORT params (wider SL to avoid noise, stronger ema filter)
SHORT_THRESHOLD   = 0.15   # tighter than 0.20 = fewer but higher confidence shorts
SHORT_TP_PCT      = 1.5
SHORT_SL_PCT      = 0.75   # 50% wider than original 0.5% to survive noise
SHORT_RT_FEE      = 0.12   # % Drift perp round-trip
DOWNTREND_MIN_PCT = -0.25  # stricter ema filter (was -0.15)

OOS_DAYS = 30
OOS_BARS = OOS_DAYS * 1440

path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
all_candles = ml_scorer.load_candles(path)
n           = len(all_candles)
train_end   = n - OOS_BARS
train_candles = all_candles[:train_end]
oos_candles   = all_candles[train_end:]
actual_days   = len(oos_candles) / 1440

print("=" * 66)
print("  PATH D — COMBINED LONG + SHORT PORTFOLIO (PYTH, 30 days)")
print("=" * 66)
print(f"  Total: {n} bars  |  OOS: {len(oos_candles)} bars ({actual_days:.1f} days)")
print(f"  LONG  : threshold={LONG_THRESHOLD}  TP={LONG_TP_PCT}%  SL={LONG_SL_PCT}%  fee={LONG_RT_FEE}%  (Jupiter)")
print(f"  SHORT : threshold={SHORT_THRESHOLD}  TP={SHORT_TP_PCT}%  SL={SHORT_SL_PCT}%  fee={SHORT_RT_FEE}%  (Drift)")
print(f"  Capital: ${CAPITAL_LONG:.0f} LONG / ${CAPITAL_SHORT:.0f} SHORT (independent pools)")
print()

print("  Training ML model on training data …")
ml_scorer.train("PYTH", train_candles, split=1.0, verbose=False)
print("  Done.")
print()

# ---------------------------------------------------------------------------
# Simulate
# ---------------------------------------------------------------------------
bal_long   = CAPITAL_LONG
bal_short  = CAPITAL_SHORT

long_trades  = []
short_trades = []

pos_long  = None
pos_short = None

day_stats: dict[int, dict] = {}   # day_idx → {"long": [], "short": []}

for i in range(WARM_UP, len(oos_candles)):
    candle  = oos_candles[i]
    day_idx = i // 1440

    if day_idx not in day_stats:
        day_stats[day_idx] = {"long": [], "short": []}

    # ── Manage LONG position ──────────────────────────────────────────────
    if pos_long is not None:
        bar_low  = candle["low"]
        bar_high = candle["high"]
        current  = candle["close"]
        held     = i - pos_long["open_idx"]

        reason = None
        exit_p = current
        if bar_low <= pos_long["tp_price"]:
            reason = "TP"; exit_p = pos_long["tp_price"]
        elif bar_high >= pos_long["sl_price"]:
            reason = "SL"; exit_p = pos_long["sl_price"]
        elif held >= MAX_HOLD:
            reason = "TIME"

        if reason:
            gross = pos_long["size"] * (exit_p - pos_long["entry"]) / pos_long["entry"]
            net   = gross - pos_long["size"] * LONG_RT_FEE / 100
            bal_long += pos_long["size"] + net
            rec = {"pnl": net, "win": net > 0, "reason": reason, "dir": "LONG"}
            long_trades.append(rec)
            day_stats[day_idx]["long"].append(rec)
            pos_long = None

    # ── Manage SHORT position ─────────────────────────────────────────────
    if pos_short is not None:
        bar_low  = candle["low"]
        bar_high = candle["high"]
        current  = candle["close"]
        held     = i - pos_short["open_idx"]

        reason = None
        exit_p = current
        if bar_low <= pos_short["tp_price"]:
            reason = "TP"; exit_p = pos_short["tp_price"]
        elif bar_high >= pos_short["sl_price"]:
            reason = "SL"; exit_p = pos_short["sl_price"]
        elif held >= MAX_HOLD:
            reason = "TIME"

        if reason:
            gross = pos_short["size"] * (pos_short["entry"] - exit_p) / pos_short["entry"]
            net   = gross - pos_short["size"] * SHORT_RT_FEE / 100
            bal_short += pos_short["size"] + net
            rec = {"pnl": net, "win": net > 0, "reason": reason, "dir": "SHORT"}
            short_trades.append(rec)
            day_stats[day_idx]["short"].append(rec)
            pos_short = None

    # ── Look for signals ──────────────────────────────────────────────────
    window = (train_candles + oos_candles[:i])[-WINDOW:]
    prob   = ml_scorer.predict("PYTH", window)
    if prob is None:
        continue

    prices   = [c["close"] for c in window]
    last     = prices[-1]
    if not last:
        continue

    ema5     = calc_ema(prices, 5)
    ema21    = calc_ema(prices, 21)
    ema_spr  = (ema5 - ema21) / last * 100.0

    # LONG signal
    if pos_long is None and prob >= LONG_THRESHOLD and ema_spr > -0.5:
        size = min(TRADE_SIZE, bal_long * 0.95)
        if size >= 1.0:
            entry = candle["close"]
            bal_long -= size
            pos_long = {
                "entry":    entry,
                "tp_price": entry * (1 + LONG_TP_PCT / 100),
                "sl_price": entry * (1 - LONG_SL_PCT / 100),
                "size":     size,
                "open_idx": i,
            }

    # SHORT signal
    if pos_short is None and prob < SHORT_THRESHOLD and ema_spr < DOWNTREND_MIN_PCT:
        size = min(TRADE_SIZE, bal_short * 0.95)
        if size >= 1.0:
            entry = candle["close"]
            bal_short -= size
            pos_short = {
                "entry":    entry,
                "tp_price": entry * (1 - SHORT_TP_PCT / 100),
                "sl_price": entry * (1 + SHORT_SL_PCT / 100),
                "size":     size,
                "open_idx": i,
            }

# Close open positions at end
for pos, direction, bal_ref, tp_pct, rt_fee, trade_list in [
    (pos_long,  "LONG",  bal_long,  LONG_TP_PCT,  LONG_RT_FEE,  long_trades),
    (pos_short, "SHORT", bal_short, SHORT_TP_PCT, SHORT_RT_FEE, short_trades),
]:
    if pos is not None:
        ep  = oos_candles[-1]["close"]
        if direction == "LONG":
            gross = pos["size"] * (ep - pos["entry"]) / pos["entry"]
        else:
            gross = pos["size"] * (pos["entry"] - ep) / pos["entry"]
        net = gross - pos["size"] * rt_fee / 100
        trade_list.append({"pnl": net, "win": net > 0, "reason": "TIME", "dir": direction})

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def stats(trades, capital):
    n_tr = len(trades)
    if n_tr == 0:
        return 0, 0, 0.0, 0.0
    wins = sum(1 for t in trades if t["win"])
    wr   = wins / n_tr * 100
    pnl  = sum(t["pnl"] for t in trades)
    return n_tr, wr, pnl, pnl / capital * 100

ln, lwr, lpnl, lret = stats(long_trades, CAPITAL_LONG)
sn, swr, spnl, sret = stats(short_trades, CAPITAL_SHORT)
total_n   = ln + sn
total_pnl = lpnl + spnl
total_ret = total_pnl / (CAPITAL_LONG + CAPITAL_SHORT) * 100

# Break-even WRs
be_long  = (TRADE_SIZE * LONG_SL_PCT / 100 + TRADE_SIZE * LONG_RT_FEE / 100) / (
           TRADE_SIZE * (LONG_TP_PCT + LONG_SL_PCT) / 100) * 100
be_short = (TRADE_SIZE * SHORT_SL_PCT / 100 + TRADE_SIZE * SHORT_RT_FEE / 100) / (
           TRADE_SIZE * (SHORT_TP_PCT + SHORT_SL_PCT) / 100) * 100

print("  RESULTS BY LEG")
print("  " + "-" * 60)
print(f"  {'Leg':<8} {'Trades':>7} {'WR%':>7} {'BE%':>7} {'Edge':>7} {'P&L':>10} {'Ret%':>8}")
print("  " + "-" * 60)
print(f"  {'LONG':<8} {ln:>7} {lwr:>6.1f}% {be_long:>6.1f}% {lwr-be_long:>+6.1f}% ${lpnl:>8.4f} {lret:>+7.2f}%")
print(f"  {'SHORT':<8} {sn:>7} {swr:>6.1f}% {be_short:>6.1f}% {swr-be_short:>+6.1f}% ${spnl:>8.4f} {sret:>+7.2f}%")
print("  " + "-" * 60)
print(f"  {'TOTAL':<8} {total_n:>7}{'':>7}{'':>7}{'':>7} ${total_pnl:>8.4f} {total_ret:>+7.2f}%")
print()

# Day-by-day coverage
days_long  = sum(1 for ds in day_stats.values() if ds["long"])
days_short = sum(1 for ds in day_stats.values() if ds["short"])
days_both  = sum(1 for ds in day_stats.values() if ds["long"] and ds["short"])
days_none  = sum(1 for ds in day_stats.values() if not ds["long"] and not ds["short"])
total_days = len(day_stats) or 1

print("  DAILY COVERAGE")
print(f"  Days with LONG  signal : {days_long:>3}  ({days_long/total_days*100:.0f}%)")
print(f"  Days with SHORT signal : {days_short:>3}  ({days_short/total_days*100:.0f}%)")
print(f"  Days with BOTH         : {days_both:>3}  ({days_both/total_days*100:.0f}%)")
print(f"  Dead days (no signals) : {days_none:>3}  ({days_none/total_days*100:.0f}%)  ← target < 20%")
print()

print(f"  Avg trades/day  : {total_n/actual_days:.1f}  (LONG: {ln/actual_days:.1f}, SHORT: {sn/actual_days:.1f})")
print(f"  Total P&L       : ${total_pnl:+.4f} over {actual_days:.1f} days")
print(f"  Daily P&L avg   : ${total_pnl/actual_days:+.3f}/day")
print(f"  Projected annual: {total_ret/actual_days*365:+.0f}% on ${CAPITAL_LONG+CAPITAL_SHORT:.0f} combined capital")
print()

# Verdict
print("=" * 66)
if total_pnl > 0:
    print("  ✓ COMBINED PORTFOLIO IS PROFITABLE")
    print(f"    LONG  edge: {lwr-be_long:+.1f}pp  |  SHORT edge: {swr-be_short:+.1f}pp")
    print(f"    Total return: {total_ret:+.2f}% over {actual_days:.0f} days")
else:
    print("  ✗ COMBINED PORTFOLIO STILL NEGATIVE")
    print(f"    LONG P&L: ${lpnl:+.4f}  |  SHORT P&L: ${spnl:+.4f}")
    if lpnl > 0:
        print(f"    → LONG LEG is profitable.  SHORT leg dragging it down.")
        print(f"      Recommendation: disable SHORT until dedicated model is trained (Path A).")
    elif spnl > 0:
        print(f"    → SHORT LEG is profitable.  LONG leg underperforming on this period.")
    else:
        print(f"    → Yesterday/this period was choppy in both directions.")
        print(f"      Consider running on 7-day window to find a more representative period.")
print("=" * 66)
