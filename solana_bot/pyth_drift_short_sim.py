"""Drift Protocol SHORT simulation — PYTH yesterday's 1440 bars.

Simulates SHORT perpetual trades using the ML model:
  Signal: prob < 0.20 AND ema5/ema21 spread < -0.15% (confirmed downtrend)
  TP:     price falls 1.5% from entry
  SL:     price rises 0.5% from entry
  TIME:   exit after 15 bars (minutes)
  Fees:   0.06% per leg = 0.12% round-trip (Drift taker)

Compare vs LONG simulation to show combined edge across market conditions.
"""

import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

import ml_scorer
from indicators import calc_ema

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CAPITAL           = 200.0
TRADE_SIZE        = 20.0      # USDC per trade (fixed size)
TP_PCT            = 1.5
SL_PCT            = 0.5
MAX_HOLD          = 15        # bars (minutes)
SHORT_THRESHOLD   = 0.20      # fire when ML prob < this
DOWNTREND_MIN_PCT = -0.15     # ema5-ema21 spread must be ≤ this %
DRIFT_ROUNDTRIP   = 0.12      # % round-trip fee (0.06 × 2)
WARM_UP           = 100       # bars needed for stable features
WINDOW            = 200       # sliding window sent to predictor
OOS_BARS          = 1440      # "yesterday" = last 1440 1-min bars

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
path = os.path.join(ml_scorer.DATA_DIR, "PYTH_1m.csv")
if not os.path.exists(path):
    print(f"ERROR: {path} not found — run fetch_history.py first")
    sys.exit(1)

all_candles = ml_scorer.load_candles(path)
n           = len(all_candles)

if n < OOS_BARS + WARM_UP + 500:
    print(f"ERROR: Not enough bars ({n}). Need at least {OOS_BARS + WARM_UP + 500}.")
    sys.exit(1)

train_candles = all_candles[: n - OOS_BARS]
oos_candles   = all_candles[n - OOS_BARS :]

oos_days = OOS_BARS / 1440

print("=" * 62)
print("  PYTH DRIFT SHORT SIMULATION — Yesterday's Data")
print("=" * 62)
print(f"  Total bars   : {n}  ({n/1440:.1f} days)")
print(f"  Train bars   : {len(train_candles)}  ({len(train_candles)/1440:.1f} days)")
print(f"  OOS bars     : {OOS_BARS}  ({oos_days:.2f} days = yesterday)")
print(f"  Trade size   : ${TRADE_SIZE:.0f} USDC  |  TP={TP_PCT}%  SL={SL_PCT}%  TIME={MAX_HOLD}m")
print(f"  Fee model    : {DRIFT_ROUNDTRIP}% round-trip (Drift perp, 4x cheaper than Jupiter)")
print(f"  Signal rule  : prob < {SHORT_THRESHOLD} AND ema_spread < {DOWNTREND_MIN_PCT}%")
print()

# ---------------------------------------------------------------------------
# Retrain ML on training portion only
# ---------------------------------------------------------------------------
print("  Training ML model on training data (split=1.0, all train bars) …")
ml_scorer.train("PYTH", train_candles, split=1.0, verbose=False)
print("  Done.")
print()

# ---------------------------------------------------------------------------
# Simulate SHORT trades over OOS window
# ---------------------------------------------------------------------------
balance    = CAPITAL
pos        = None
trades     = []
signal_cnt = 0
skip_low_bal = 0
skip_no_trend = 0

for i in range(WARM_UP, len(oos_candles)):
    candle = oos_candles[i]

    # ── Manage existing SHORT position ────────────────────────────────────
    if pos is not None:
        bar_low  = candle["low"]
        bar_high = candle["high"]
        current  = candle["close"]
        held     = i - pos["open_idx"]

        reason = None
        if bar_low <= pos["tp_price"]:
            reason = "TP"
            exit_price = pos["tp_price"]            # filled at TP price
        elif bar_high >= pos["sl_price"]:
            reason = "SL"
            exit_price = pos["sl_price"]            # filled at SL price
        elif held >= MAX_HOLD:
            reason = "TIME"
            exit_price = current

        if reason:
            gross   = pos["size"] * (pos["entry"] - exit_price) / pos["entry"]
            fees    = pos["size"] * DRIFT_ROUNDTRIP / 100
            net_pnl = gross - fees
            balance += pos["size"] + net_pnl        # return margin + P&L
            trades.append({
                "reason":    reason,
                "entry":     pos["entry"],
                "exit":      exit_price,
                "pnl":       net_pnl,
                "win":       net_pnl > 0,
                "bar_open":  pos["open_idx"],
                "bar_close": i,
            })
            pos = None
        continue   # don't scan for new signal while in trade

    # ── Look for SHORT signal ─────────────────────────────────────────────
    window = (train_candles + oos_candles[:i])[-WINDOW:]
    prob   = ml_scorer.predict("PYTH", window)
    if prob is None or prob >= SHORT_THRESHOLD:
        continue

    prices = [c["close"] for c in window]
    last   = prices[-1]
    if not last:
        continue

    ema5         = calc_ema(prices, 5)
    ema21        = calc_ema(prices, 21)
    ema_spr_pct  = (ema5 - ema21) / last * 100.0

    if ema_spr_pct >= DOWNTREND_MIN_PCT:
        skip_no_trend += 1
        continue

    signal_cnt += 1
    size = min(TRADE_SIZE, balance * 0.95)
    if size < 1.0:
        skip_low_bal += 1
        continue

    entry    = candle["close"]   # enter at close of signal bar
    tp_price = entry * (1 - TP_PCT / 100)
    sl_price = entry * (1 + SL_PCT / 100)
    balance -= size              # lock margin

    pos = {
        "entry":    entry,
        "tp_price": tp_price,
        "sl_price": sl_price,
        "size":     size,
        "open_idx": i,
        "prob":     prob,
        "ema_spr":  ema_spr_pct,
    }

# Close any open position at last bar
if pos is not None:
    last_candle = oos_candles[-1]
    exit_price  = last_candle["close"]
    gross   = pos["size"] * (pos["entry"] - exit_price) / pos["entry"]
    fees    = pos["size"] * DRIFT_ROUNDTRIP / 100
    net_pnl = gross - fees
    balance += pos["size"] + net_pnl
    trades.append({
        "reason": "TIME", "entry": pos["entry"], "exit": exit_price,
        "pnl": net_pnl, "win": net_pnl > 0,
    })

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
n_trades  = len(trades)
wins      = sum(1 for t in trades if t["win"])
losses    = n_trades - wins
total_pnl = sum(t["pnl"] for t in trades)
win_rate  = wins / n_trades * 100 if n_trades else 0
total_fees = n_trades * TRADE_SIZE * DRIFT_ROUNDTRIP / 100

exit_counts = {}
for t in trades:
    exit_counts[t["reason"]] = exit_counts.get(t["reason"], 0) + 1

tp_pnl  = sum(t["pnl"] for t in trades if t["reason"] == "TP")
sl_pnl  = sum(t["pnl"] for t in trades if t["reason"] == "SL")
time_pnl = sum(t["pnl"] for t in trades if t["reason"] == "TIME")

net_return = total_pnl / CAPITAL * 100

print("=" * 62)
print(f"  Signals fired  : {signal_cnt}  ({signal_cnt/oos_days:.1f}/day)")
print(f"    Skipped (no trend)   : {skip_no_trend}")
print(f"    Skipped (low balance): {skip_low_bal}")
print(f"  Trades taken   : {n_trades}  ({n_trades/oos_days:.1f}/day)")
print(f"  Win rate       : {win_rate:.1f}%  ({wins}W / {losses}L)")
print(f"  Exit reasons   : TP={exit_counts.get('TP',0)}  SL={exit_counts.get('SL',0)}  TIME={exit_counts.get('TIME',0)}")
print()
print(f"  P&L by reason  :")
print(f"    TP   trades: {exit_counts.get('TP',0):3d}  →  ${tp_pnl:+.4f}")
print(f"    SL   trades: {exit_counts.get('SL',0):3d}  →  ${sl_pnl:+.4f}")
print(f"    TIME trades: {exit_counts.get('TIME',0):3d}  →  ${time_pnl:+.4f}")
print()
print(f"  Starting bal   : ${CAPITAL:.2f}")
print(f"  Ending bal     : ${balance:.4f}")
print(f"  Net P&L        : ${total_pnl:+.4f} USDC")
print(f"  Net return     : {net_return:+.2f}%  over {oos_days:.2f} days")
print(f"  Total fees paid: ${total_fees:.4f}  (Drift 0.12% vs Jupiter 0.50%)")
print()
if n_trades:
    print(f"  Avg P&L/trade  : ${total_pnl/n_trades:+.4f}")
    print(f"  Best trade     : ${max(t['pnl'] for t in trades):+.4f}")
    print(f"  Worst trade    : ${min(t['pnl'] for t in trades):+.4f}")
    avg_tp_gain = TRADE_SIZE * TP_PCT / 100 - TRADE_SIZE * DRIFT_ROUNDTRIP / 100
    avg_sl_loss = TRADE_SIZE * SL_PCT / 100 + TRADE_SIZE * DRIFT_ROUNDTRIP / 100
    break_even  = avg_sl_loss / (avg_tp_gain + avg_sl_loss) * 100
    print(f"  Break-even WR  : {break_even:.1f}%  (Drift fees; Jupiter would be {(TRADE_SIZE*(SL_PCT/100)+TRADE_SIZE*0.50/100)/(TRADE_SIZE*(TP_PCT/100)-TRADE_SIZE*0.50/100+TRADE_SIZE*(SL_PCT/100)+TRADE_SIZE*0.50/100)*100:.1f}%)")
print()
print(f"  Annual proj    : {net_return/oos_days*365:+.0f}%/yr  on ${CAPITAL:.0f} capital")
print(f"  Daily proj     : ${total_pnl/oos_days:+.3f}/day  (extrapolated)")
print("=" * 62)
print()

if n_trades == 0:
    print("  No trades fired during this window.")
    print("  PYTH may have been in an uptrend yesterday (prob stayed > 0.20).")
    print("  This is correct — SHORT signals only fire in confirmed downtrends.")
else:
    if win_rate >= 55:
        verdict = "POSITIVE EDGE — model identifies downtrends well"
    elif win_rate >= 43:
        verdict = "MARGINAL EDGE — near break-even (threshold tuning may help)"
    else:
        verdict = "BELOW BREAK-EVEN — downtrend yesterday was too volatile for SL=0.5%"
    print(f"  Verdict: {verdict}")
