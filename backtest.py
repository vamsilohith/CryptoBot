"""Backtester for the NEXUS SCALPER strategy.

Replays cached 1-minute candles (data/<PAIR>_1m.csv from fetch_history.py) and
simulates the SAME entry/exit rules as the live bot, reusing scorer.score() and
the shared strategy.py exit logic, with HONEST taker fees (config.EFFECTIVE_FEE_PCT)
and per-fill slippage (config.SLIPPAGE_PCT). It answers the only question that
matters before risking money: does the signal have positive expectancy after
costs?

One position per pair at a time, fixed notional, trade-level stats aggregated
across pairs (portfolio sizing/concurrency is a separate concern that does not
change per-trade expectancy). Intrabar fills are conservative: if a candle could
hit both SL and TP, SL is assumed first.

Usage:
    python backtest.py                 # all pairs cached in data/
    python backtest.py BTC-USD ETH-USD
    python backtest.py --notional 200 --walkforward
"""

import argparse
import csv
import glob
import os

import config
import scorer
import strategy

MIN_HISTORY = 30
MAX_PRICES = 100
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_candles(pair):
    path = os.path.join(DATA_DIR, f"{pair}_1m.csv")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.append({
                "start": int(row["start"]),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })
    out.sort(key=lambda c: c["start"])
    return out


def _slip(price, side):
    s = config.SLIPPAGE_PCT / 100.0
    return price * (1 + s) if side == "buy" else price * (1 - s)


def backtest_pair(pair, candles, notional):
    """Return a list of trade dicts for one pair."""
    trades = []
    window = []
    pos = None
    cooldown_until = 0
    max_hold = config.MAX_HOLD_MINUTES * 60 if config.MAX_HOLD_MINUTES > 0 else None

    for c in candles:
        window.append(c["close"])
        if len(window) > MAX_PRICES:
            del window[: len(window) - MAX_PRICES]
        if len(window) < MIN_HISTORY:
            continue

        if pos is not None:
            # --- manage the open position against THIS candle (conservative) ---
            strategy.update_high_water(pos, c["high"])
            exit_price, reason = None, None
            if c["low"] <= pos["sl_price"]:
                exit_price, reason = pos["sl_price"], "SL"
            elif c["high"] >= pos["tp_price"]:
                exit_price, reason = pos["tp_price"], "TP"
            else:
                trail = strategy.trail_stop_price(pos)
                if trail is not None and c["low"] <= trail:
                    exit_price, reason = trail, "TRAIL"
                elif max_hold and (c["start"] - pos["entry_ts"]) >= max_hold:
                    # time-stop only if leaving green after fees (matches live)
                    if strategy.net_pnl(pos["entry_price"], pos["base_size"],
                                        c["close"]) > 0:
                        exit_price, reason = c["close"], "TIME"

            if reason:
                fill = _slip(exit_price, "sell")
                pnl = strategy.net_pnl(pos["entry_price"], pos["base_size"], fill)
                trades.append({
                    "pair": pair, "reason": reason, "pnl": pnl,
                    "pnl_pct": pnl / notional * 100.0,
                    "minutes": (c["start"] - pos["entry_ts"]) / 60.0,
                })
                pos = None
                cooldown_until = c["start"] + config.COOLDOWN_SECONDS
            continue

        # --- flat: look for an entry ---
        if c["start"] < cooldown_until:
            continue
        result = scorer.score(window)
        if result["action"] != "BUY":
            continue
        entry = _slip(c["close"], "buy")
        base_size = notional / entry
        pos = {
            "entry_price": entry, "base_size": base_size, "entry_ts": c["start"],
            "tp_price": entry * (1 + result["tp_pct"] / 100.0),
            "sl_price": entry * (1 - result["sl_pct"] / 100.0),
        }
        strategy.init_trailing(pos)

    return trades


def summarize(trades, label, notional):
    n = len(trades)
    if n == 0:
        print(f"\n[{label}] no trades")
        return
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in losses)
    net = sum(t["pnl"] for t in trades)
    win_rate = len(wins) / n * 100.0
    avg_win = (gross_win / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    expectancy = net / n

    # max drawdown on the cumulative equity curve
    equity, peak, max_dd = 0.0, 0.0, 0.0
    for t in trades:
        equity += t["pnl"]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    reasons = {}
    for t in trades:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1

    print(f"\n=== {label} ===")
    print(f"Trades:        {n}  (notional ${notional:.0f}/trade)")
    print(f"Win rate:      {win_rate:.1f}%   (need ~{_breakeven_wr():.0f}% to break even)")
    print(f"Net P&L:       ${net:+.2f}   ({net / notional * 100:+.1f}% of one notional)")
    print(f"Expectancy:    ${expectancy:+.3f}/trade   ({expectancy / notional * 100:+.3f}%)")
    print(f"Avg win/loss:  +${avg_win:.2f} / -${avg_loss:.2f}")
    print(f"Profit factor: {profit_factor:.2f}   (>1 = profitable)")
    print(f"Max drawdown:  ${max_dd:.2f}")
    print(f"Exits:         {reasons}")


def _breakeven_wr():
    """Break-even win rate for the trending floor TP1.5/SL0.7 at current fee."""
    tp, sl, fee = 1.5, 0.7, config.ROUND_TRIP_FEE_PCT
    return (sl + fee) / (tp + sl) * 100.0


def main():
    parser = argparse.ArgumentParser(description="NEXUS SCALPER backtester")
    parser.add_argument("pairs", nargs="*", help="pairs to test (default: all cached)")
    parser.add_argument("--notional", type=float, default=100.0)
    parser.add_argument("--walkforward", action="store_true",
                        help="also report first-half vs second-half (overfit check)")
    args = parser.parse_args()

    if args.pairs:
        pairs = [p.upper() for p in args.pairs]
    else:
        pairs = sorted(os.path.basename(p)[:-7]
                       for p in glob.glob(os.path.join(DATA_DIR, "*_1m.csv")))
    if not pairs:
        print("No data. Run: python fetch_history.py --all --days 30")
        return

    print(f"Backtest | fee round-trip {config.ROUND_TRIP_FEE_PCT:.2f}% "
          f"({config.ORDER_TYPE}) | slippage {config.SLIPPAGE_PCT}% | "
          f"min_score {config.MIN_SCORE} | trail {config.TRAIL_PCT}%")

    all_trades = []
    per_pair = {}
    for pair in pairs:
        candles = load_candles(pair)
        if len(candles) < MIN_HISTORY + 5:
            print(f"  {pair}: not enough data ({len(candles)} candles)")
            continue
        trades = backtest_pair(pair, candles, args.notional)
        per_pair[pair] = sum(t["pnl"] for t in trades)
        all_trades.extend(trades)
        print(f"  {pair}: {len(trades)} trades, ${per_pair[pair]:+.2f}")

    summarize(all_trades, "ALL PAIRS", args.notional)

    if args.walkforward and all_trades:
        half = len(all_trades) // 2
        summarize(all_trades[:half], "FIRST HALF (by trade order)", args.notional)
        summarize(all_trades[half:], "SECOND HALF (by trade order)", args.notional)


if __name__ == "__main__":
    main()
