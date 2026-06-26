"""
Simulation: old (30s close-only) vs new (2s high-tracking) position management.

Both strategies use identical ML signals and entry logic on the same PYTH OOS
bars. The only difference is how they detect the exit:

  OLD - exit checked once per bar using only the bar's closing price.
        Bar high is synthetic: max(open, close) - misses intrabar spikes.

  NEW - exit checked every 2 seconds using a simulated intrabar price path
        (interpolated open -> high -> close across 30 sub-ticks per bar).
        Trail arms the moment a sub-tick crosses TP, giving much earlier exits.
"""
import csv, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

import config, ml_scorer
config.reload()

SYMBOL     = "PYTH"
CAPITAL    = 224.0
TRADE_PCT  = 0.09       # 9% of balance per trade ~$20
MIN_TRADE  = 5.0
TP_PCT     = 1.5 / 100
SL_PCT     = 0.5 / 100
MAX_HOLD   = 15         # bars (minutes)
TRAIL_PCT  = 0.3 / 100
THRESHOLD  = 0.62
FEE_RT     = config.ROUND_TRIP_FEE_PCT / 100
FAST_SUBS  = 30         # sub-ticks per bar (simulates 2-second polling in 60s bar)

# ── load PYTH data ────────────────────────────────────────────────────────────
data_path = os.path.join(os.path.dirname(__file__), "data", f"{SYMBOL}_1m.csv")
candles = []
with open(data_path, newline="") as f:
    for row in csv.DictReader(f):
        c = float(row["close"])
        candles.append({
            "open":   float(row.get("open",  c)),
            "high":   float(row.get("high",  c)),
            "low":    float(row.get("low",   c)),
            "close":  c,
            "volume": float(row.get("volume", 0)),
        })

WARM_UP  = ml_scorer.WARM_UP
n_train  = int(len(candles) * 0.70)
oos_bars = candles[n_train:]

print(f"PYTH: {len(candles)} total bars | train={n_train} | OOS={len(oos_bars)} ({len(oos_bars)/60:.1f}h)")

# ── train model ───────────────────────────────────────────────────────────────
print("Training...", end=" ", flush=True)
pkg = ml_scorer.train(SYMBOL, candles[:n_train], split=0.90, verbose=False)
mu, sig, w = np.array(pkg["mu"]), np.array(pkg["sig"]), np.array(pkg["w"])
pa, pb     = pkg["platt_a"], pkg["platt_b"]
X_all      = ml_scorer.compute_features(candles)

def _prob(i):
    x     = (X_all[i] - mu) / sig
    raw   = float(ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w)]))[0])
    logit = math.log(raw / (1 - raw + 1e-10))
    return float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])

print("done.\n")


# ── simulate ──────────────────────────────────────────────────────────────────
def simulate(use_bar_high: bool):
    """
    use_bar_high=False  OLD: exit decisions use bar close price only.
    use_bar_high=True   NEW: simulate 30 sub-ticks per bar; trail can arm
                             on the intrabar spike even if close is below TP.
    """
    balance = CAPITAL
    trades  = []
    i = 0  # current OOS bar index

    while i < len(oos_bars):
        bar_idx = n_train + i

        # ── skip until warm-up satisfied ──────────────────────────────────────
        if bar_idx < WARM_UP:
            i += 1
            continue

        # ── check for entry signal ────────────────────────────────────────────
        prob = _prob(bar_idx)
        if prob < THRESHOLD:
            i += 1
            continue

        # ── open position ─────────────────────────────────────────────────────
        entry_bar = oos_bars[i]
        entry     = entry_bar["close"] * 1.001   # 0.1% entry slippage
        size      = max(balance * TRADE_PCT, MIN_TRADE)
        tp_price  = entry * (1 + TP_PCT)
        sl_price  = entry * (1 - SL_PCT)

        high_water   = entry
        trail_active = False
        exit_price   = None
        exit_reason  = None
        hold          = 0

        # ── manage position bar by bar ────────────────────────────────────────
        for j in range(i + 1, min(i + MAX_HOLD + 1, len(oos_bars))):
            fbar = oos_bars[j]
            hold += 1

            if use_bar_high:
                # NEW: simulate sub-ticks — price path: open -> high -> close
                # This mimics what a 2-second Jupiter Price API poll sees.
                sub = (
                    list(np.linspace(fbar["open"], fbar["high"],  FAST_SUBS // 2)) +
                    list(np.linspace(fbar["high"], fbar["close"], FAST_SUBS // 2))
                )
                for tick in sub:
                    # SL check first
                    if tick <= sl_price:
                        exit_price  = sl_price
                        exit_reason = "SL"
                        break
                    # Arm trail when price clears TP
                    if tick >= tp_price and not trail_active:
                        trail_active = True
                    # Update high-water
                    if trail_active and tick > high_water:
                        high_water = tick
                    # Trail fire
                    if trail_active and tick <= high_water * (1 - TRAIL_PCT):
                        exit_price  = high_water * (1 - TRAIL_PCT)
                        exit_reason = "TRAIL"
                        break
                if exit_reason:
                    break

            else:
                # OLD: only bar close
                fc = fbar["close"]
                if fc <= sl_price:
                    exit_price  = sl_price
                    exit_reason = "SL"
                    break
                if fc >= tp_price and not trail_active:
                    trail_active = True
                if trail_active and fc > high_water:
                    high_water = fc
                if trail_active and fc <= high_water * (1 - TRAIL_PCT):
                    exit_price  = high_water * (1 - TRAIL_PCT)
                    exit_reason = "TRAIL"
                    break

        if exit_reason is None:
            # time-stop: exit at close of the last bar held
            last_j   = min(i + MAX_HOLD, len(oos_bars) - 1)
            exit_price  = oos_bars[last_j]["close"]
            exit_reason = "TIME"
            hold         = last_j - i

        tokens  = size / entry
        net_pnl = tokens * exit_price - size - size * FEE_RT
        balance += net_pnl
        trades.append({"reason": exit_reason, "net_pnl": net_pnl, "win": net_pnl > 0})

        i += hold + 1   # advance past the closed position

    return trades, balance


old_trades, old_bal = simulate(use_bar_high=False)
new_trades, new_bal = simulate(use_bar_high=True)


# ── report ────────────────────────────────────────────────────────────────────
def _report(label, trades, final_bal):
    n   = len(trades)
    wr  = sum(1 for t in trades if t["win"]) / max(n, 1) * 100
    pnl = sum(t["net_pnl"] for t in trades)
    exits = {}
    for t in trades:
        exits[t["reason"]] = exits.get(t["reason"], 0) + 1

    print(f"\n{'-'*54}")
    print(f"  {label}")
    print(f"{'-'*54}")
    print(f"  Trades   : {n}")
    print(f"  Win rate : {wr:.1f}%")
    print(f"  Net P&L  : ${pnl:+.2f}")
    print(f"  Balance  : ${final_bal:.2f}  (started ${CAPITAL:.2f})")
    print(f"  Exits    : ", end="")
    for r in ["TRAIL", "SL", "TIME"]:
        c = exits.get(r, 0)
        print(f"{r}={c}({c/max(n,1)*100:.0f}%)  ", end="")
    print()

_report("OLD - 30s close-only", old_trades, old_bal)
_report("NEW - 2s high-tracking", new_trades, new_bal)

old_pnl = sum(t["net_pnl"] for t in old_trades)
new_pnl = sum(t["net_pnl"] for t in new_trades)
old_wr  = sum(1 for t in old_trades if t["win"]) / max(len(old_trades), 1) * 100
new_wr  = sum(1 for t in new_trades if t["win"]) / max(len(new_trades), 1) * 100

print(f"\n{'='*54}")
print(f"  FAST LOOP IMPROVEMENT")
print(f"{'='*54}")
print(f"  Win rate : {old_wr:.1f}% -> {new_wr:.1f}%  ({new_wr - old_wr:+.1f}pp)")
print(f"  Net P&L  : ${old_pnl:+.2f} -> ${new_pnl:+.2f}  ({new_pnl - old_pnl:+.2f} USDC)")
print(f"  Trades   : {len(old_trades)} -> {len(new_trades)}")
print(f"{'='*54}")
