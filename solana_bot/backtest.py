"""Backtest the Solana momentum strategy on cached GeckoTerminal OHLCV candles.

Usage:
    python backtest.py                      # all pairs in data/ folder
    python backtest.py JTO BONK             # specific symbols
    python backtest.py JTO --notional 100   # custom trade size
    python backtest.py --walkforward        # 70/30 in-sample / out-of-sample split

Reads data/<SYMBOL>_1m.csv files written by fetch_history.py.
Uses the same scorer.score() and strategy.price_exit_reason() as the live bot
so backtest and live decisions are always identical.

Fee model (honest):
  - EFFECTIVE_FEE_PCT per side (from config, default 0.25 %)
  - SLIPPAGE_PCT / 2 added per side (default 0.25 %)
  - Total round-trip: ~1.0 % (vs Coinbase's 1.2 %)
Conservative intrabar: if a candle spans both SL and TP, SL is assumed first.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import config
import scorer as sc
import strategy as st
from price_feed import SimulatedFeed

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WARM_UP  = 60   # bars before signals are considered (indicator warm-up)


def _load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "ts":    int(float(row["timestamp"])),
                "open":  float(row["open"]),
                "high":  float(row["high"]),
                "low":   float(row["low"]),
                "close": float(row["close"]),
            })
    return rows


def _run_symbol(symbol: str, candles: list[dict], notional: float) -> dict:
    """Simulate one pass through a candle series. Returns per-symbol stats."""
    feed = SimulatedFeed({symbol: []})

    trades, wins, losses = 0, 0, 0
    total_pnl = 0.0
    peak_pnl  = 0.0
    max_dd    = 0.0
    pos       = None
    exit_counts = {"TP": 0, "SL": 0, "TRAIL": 0, "TIME": 0}

    for i, bar in enumerate(candles):
        feed.push(symbol, bar["close"])
        prices = feed.prices_for(symbol)

        # Manage open position: conservative intrabar — test SL price before TP
        if pos is not None:
            held = i - pos["open_bar"]
            reason = None

            # Intrabar SL check first (conservative)
            if bar["low"] <= pos["sl_price"]:
                reason = "SL"
                exit_price = pos["sl_price"]
            elif bar["high"] >= pos["tp_price"]:
                reason = "TP"
                exit_price = pos["tp_price"]
            elif config.TRAIL_PCT > 0:
                st.update_high_water(pos, bar["high"])
                stop = st.trail_stop_price(pos)
                if stop and bar["low"] <= stop:
                    reason = "TRAIL"
                    exit_price = stop
            if reason is None and held >= config.MAX_HOLD_MINUTES:
                reason = "TIME"
                exit_price = bar["close"]

            if reason:
                pnl = st.net_pnl(pos["entry_price"], pos["base_size"], exit_price)
                total_pnl += pnl
                trades    += 1
                exit_counts[reason] += 1
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                peak_pnl = max(peak_pnl, total_pnl)
                dd = peak_pnl - total_pnl
                max_dd = max(max_dd, dd)
                pos = None

        # Look for new entry (only if no position open)
        if pos is None and i >= WARM_UP:
            result = sc.score(prices, config.MIN_SCORE)
            if result["action"] == "BUY":
                entry = bar["close"]
                tp_pct, sl_pct = result["tp_pct"], result["sl_pct"]
                if sl_pct <= 0:
                    continue
                pos = {
                    "entry_price": entry,
                    "base_size":   notional / entry,
                    "tp_price":    entry * (1 + tp_pct / 100),
                    "sl_price":    entry * (1 - sl_pct / 100),
                    "open_bar":    i,
                    "high_water":  entry,
                    "trail_active": False,
                }
                st.init_trailing(pos)

    win_rate   = wins / trades * 100 if trades else 0
    avg_pnl    = total_pnl / trades if trades else 0
    avg_pnl_pct = avg_pnl / notional * 100 if notional else 0

    return {
        "symbol":      symbol,
        "trades":      trades,
        "wins":        wins,
        "losses":      losses,
        "win_rate":    win_rate,
        "total_pnl":   total_pnl,
        "avg_pnl":     avg_pnl,
        "avg_pnl_pct": avg_pnl_pct,
        "max_dd":      max_dd,
        "exit_counts": exit_counts,
    }


def _print_summary(results: list[dict], notional: float):
    sep = "-" * 72
    print(f"\n{'SOLANA MOMENTUM BACKTEST':^72}")
    print(sep)
    print(f"{'Symbol':<8} {'Trades':>6} {'Win%':>6} {'AvgPnL':>8} {'AvgPnL%':>8} "
          f"{'TotPnL':>9} {'MaxDD':>8}")
    print(sep)

    agg_trades = agg_wins = 0
    agg_pnl = agg_dd = 0.0

    for r in results:
        print(f"{r['symbol']:<8} {r['trades']:>6} {r['win_rate']:>5.1f}% "
              f"${r['avg_pnl']:>7.3f} {r['avg_pnl_pct']:>7.2f}% "
              f"${r['total_pnl']:>8.2f} ${r['max_dd']:>7.2f}")
        agg_trades += r["trades"]
        agg_wins   += r["wins"]
        agg_pnl    += r["total_pnl"]
        agg_dd      = max(agg_dd, r["max_dd"])

    print(sep)
    agg_wr   = agg_wins / agg_trades * 100 if agg_trades else 0
    agg_avg  = agg_pnl / agg_trades if agg_trades else 0
    agg_avgp = agg_avg / notional * 100 if notional else 0
    print(f"{'TOTAL':<8} {agg_trades:>6} {agg_wr:>5.1f}% "
          f"${agg_avg:>7.3f} {agg_avgp:>7.2f}% "
          f"${agg_pnl:>8.2f} ${agg_dd:>7.2f}")
    print(sep)

    print("\nExit reasons (all symbols combined):")
    combined = {"TP": 0, "SL": 0, "TRAIL": 0, "TIME": 0}
    for r in results:
        for k, v in r["exit_counts"].items():
            combined[k] += v
    for reason, count in combined.items():
        pct = count / agg_trades * 100 if agg_trades else 0
        print(f"  {reason:<6} {count:>4}  ({pct:.1f}%)")

    print(f"\nRound-trip fee assumed: {config.ROUND_TRIP_FEE_PCT:.2f}% "
          f"(+ {config.SLIPPAGE_PCT:.2f}% slippage per side)")
    print(f"Notional per trade: ${notional:.2f}  |  MIN_SCORE: {config.MIN_SCORE}")


def main():
    parser = argparse.ArgumentParser(description="Solana momentum backtest")
    parser.add_argument("symbols", nargs="*", help="Symbols to backtest (default: all in data/)")
    parser.add_argument("--notional", type=float, default=config.TRADE_SIZE_USDC,
                        help="USDC trade size per signal")
    parser.add_argument("--walkforward", action="store_true",
                        help="Use first 70%% as in-sample, report on last 30%%")
    args = parser.parse_args()

    # Discover CSV files
    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        symbols = [
            f.replace("_1m.csv", "")
            for f in os.listdir(DATA_DIR)
            if f.endswith("_1m.csv")
        ] if os.path.isdir(DATA_DIR) else []

    if not symbols:
        print("No data files found. Run fetch_history.py first.")
        sys.exit(1)

    results = []
    for sym in sorted(symbols):
        path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
        if not os.path.exists(path):
            print(f"  {sym}: no data file — skipping")
            continue
        candles = _load_csv(path)
        if args.walkforward:
            split = int(len(candles) * 0.70)
            candles = candles[split:]
            print(f"  {sym}: walk-forward OOS ({len(candles)} bars)")
        else:
            print(f"  {sym}: {len(candles)} bars")

        if len(candles) < WARM_UP + 10:
            print(f"  {sym}: too few bars — skipping")
            continue
        results.append(_run_symbol(sym, candles, args.notional))

    if results:
        _print_summary(results, args.notional)


if __name__ == "__main__":
    main()
