"""Bar-by-bar backtest on the last N hours of Kraken data.

Simulates the exact same logic as main.py:
  - Dual LONG/SHORT models with AUC > 0.52 guard
  - TP / SL / TIME-stop position management
  - 0.12% round-trip fee per trade
  - 20% of remaining balance per trade, max 5 concurrent positions

Usage:
    python backtest.py            # last 3 hours, all symbols
    python backtest.py --hours 6  # last 6 hours
    python backtest.py --symbols BTC ETH
"""
import argparse
import os
import sys

import numpy as np

import history
import ml_scorer
from drift_markets import get_tp_sl, get_horizon, get_kraken_pair

# ── constants (mirror .env defaults) ─────────────────────────────────────────
CAPITAL       = 1000.0
TRADE_PCT     = 0.20
MAX_CONCURRENT= 5
MAX_HOLD_BARS = 15       # 15-minute time-stop (1 bar = 1 minute)
THRESHOLD      = 0.65    # raised from 0.55 — fewer but higher-quality signals
TAKER_FEE_PCT  = 0.12    # round-trip %
AUC_MIN        = 0.52    # minimum AUC to trade a direction
MIN_BASE_WR    = 0.01    # minimum base win rate to trade a direction
TIME_COOLDOWN  = 5       # bars to wait after TIME exit
BREAKEVEN_PCT  = 0.14    # % gross gain to be profitable after 0.12% fee
PROFIT_TRAIL   = 0.08    # % pullback from peak to trigger profit-trail exit

# Per-symbol threshold overrides — tighten for over-trading symbols
SYMBOL_THRESHOLDS = {
    "BTC": 0.13,   # low base_wr means calibrated probs cluster 0.05-0.20
    "ETH": 0.40,
    "SOL": 0.72,   # over-trades at default threshold
}

SYMBOLS = ["BTC", "ETH", "XRP", "SOL"]

# ── helpers ───────────────────────────────────────────────────────────────────

def simulate(symbol: str, candles: list[dict], test_start: int,
             balance_ref: list, positions_ref: dict, trades: list,
             tp: float, sl: float, horizon: int,
             auc_long: float, auc_short: float,
             base_wr: float, base_wr_short: float,
             cooldowns: dict):
    """Run bar-by-bar simulation on candles[test_start:].

    balance_ref is a mutable [float] so callers share one balance.
    positions_ref and cooldowns are shared across all symbols.
    """
    long_ok   = base_wr       > MIN_BASE_WR and auc_long  > AUC_MIN
    short_ok  = base_wr_short > MIN_BASE_WR and auc_short > AUC_MIN
    threshold = SYMBOL_THRESHOLDS.get(symbol, THRESHOLD)

    n = len(candles)
    for i in range(test_start, n):
        bar   = candles[i]
        price = bar["close"]
        high  = bar["high"]
        low   = bar["low"]

        # ── manage open position for this symbol ──────────────────────────────
        pos = positions_ref.get(symbol)
        if pos:
            entry     = pos["entry"]
            direction = pos["direction"]
            sl_price  = pos["sl_price"]
            size_usd  = pos["size_usd"]
            age       = i - pos["open_bar"]

            # Use high/low for SL touch simulation; use close for profit-trail
            hit_sl = (low  <= sl_price) if direction == "long" else (high >= sl_price)

            # Gross P&L at close price (%)
            if direction == "long":
                pnl_gross_pct = (price - entry) / entry * 100
            else:
                pnl_gross_pct = (entry - price) / entry * 100

            # Profit-trail: once above break-even, track peak and trail exit
            reason = None
            exit_price = None
            if hit_sl:
                exit_price = sl_price
                reason = "SL"
            elif pnl_gross_pct >= BREAKEVEN_PCT:
                # Update profit peak using the favourable extreme of this bar
                if direction == "long":
                    peak = max(pos.get("profit_peak", high), high)
                    pos["profit_peak"] = peak
                    trail_price = peak * (1 - PROFIT_TRAIL / 100)
                    if price <= trail_price:
                        exit_price = price
                        reason = "TRAIL"
                else:
                    peak = min(pos.get("profit_peak", low), low)
                    pos["profit_peak"] = peak
                    trail_price = peak * (1 + PROFIT_TRAIL / 100)
                    if price >= trail_price:
                        exit_price = price
                        reason = "TRAIL"
            # Time-stop only when NOT profitable — never cut a winner
            elif age >= MAX_HOLD_BARS and pnl_gross_pct <= 0:
                exit_price = price
                reason = "TIME"

            if reason:
                if direction == "long":
                    pnl_pct = (exit_price - entry) / entry
                else:
                    pnl_pct = (entry - exit_price) / entry
                gross   = size_usd * pnl_pct
                fee     = size_usd * TAKER_FEE_PCT / 100
                net_pnl = gross - fee
                balance_ref[0] += size_usd + net_pnl
                trades.append({
                    "symbol": symbol, "direction": direction,
                    "entry": entry, "exit": exit_price,
                    "pnl": net_pnl, "reason": reason, "bar": i,
                })
                del positions_ref[symbol]
                if reason in ("SL", "TIME"):
                    cooldowns[symbol] = i + (TIME_COOLDOWN if reason == "TIME" else 3)
                pos = None

        # ── check for new signal ──────────────────────────────────────────────
        if pos is not None:
            continue
        if i < cooldowns.get(symbol, 0):
            continue
        if len(positions_ref) >= MAX_CONCURRENT:
            continue
        if balance_ref[0] < 1.0:
            continue

        preds = ml_scorer.predict(symbol, candles[:i + 1])
        if preds is None:
            continue

        prob_long  = preds["long"]
        prob_short = preds["short"]
        size_usd   = min(balance_ref[0] * TRADE_PCT, balance_ref[0] * 0.95)

        if prob_long >= threshold and long_ok:
            direction = "long"
            sl_price  = price * (1 - sl / 100)
            prob      = prob_long
        elif prob_short >= threshold and short_ok:
            direction = "short"
            sl_price  = price * (1 + sl / 100)
            prob      = prob_short
        else:
            continue

        balance_ref[0] -= size_usd
        positions_ref[symbol] = {
            "entry": price, "direction": direction,
            "sl_price": sl_price,
            "size_usd": size_usd, "open_bar": i, "prob": prob,
        }


def run_backtest(symbols: list[str], test_hours: int):
    print(f"\n{'='*60}")
    print(f"  BACKTEST -- last {test_hours}h of Kraken 1m data")
    print(f"  Capital: ${CAPITAL:,.2f}  |  Trade: {TRADE_PCT*100:.0f}%  |  Fee: {TAKER_FEE_PCT}% RT")
    print(f"  TP/SL: per-symbol  |  Time-stop: {MAX_HOLD_BARS}m  |  AUC min: {AUC_MIN}")
    print(f"{'='*60}\n")

    balance    = [CAPITAL]
    positions  = {}
    cooldowns  = {}
    all_trades = []
    test_bars  = test_hours * 60

    for symbol in symbols:
        candles = history.load(symbol)
        if len(candles) < 200:
            print(f"  {symbol}: insufficient data ({len(candles)} bars) — skipping")
            continue

        tp, sl  = get_tp_sl(symbol, 1.0, 0.5)
        horizon = get_horizon(symbol)

        # Train on everything BEFORE the test window
        train_candles = candles[:-test_bars] if test_bars < len(candles) else candles[:int(len(candles)*0.7)]
        test_start    = len(candles) - test_bars if test_bars < len(candles) else int(len(candles)*0.7)

        if len(train_candles) < 200:
            print(f"  {symbol}: not enough training bars — skipping")
            continue

        print(f"  {symbol}: training on {len(train_candles)} bars, testing on {len(candles)-test_start} bars...")
        pkg = ml_scorer.train(symbol, train_candles, tp_pct=tp, sl_pct=sl,
                              horizon=horizon, verbose=True)
        m = pkg["metrics"]

        simulate(
            symbol, candles, test_start,
            balance, positions, all_trades,
            tp, sl, horizon,
            auc_long=m["auc"],            auc_short=m.get("auc_short", 0.5),
            base_wr=m["base_wr"],         base_wr_short=m.get("base_wr_short", 0.0),
            cooldowns=cooldowns,
        )

    # Close any still-open positions at last price
    for sym, pos in list(positions.items()):
        candles  = history.load(sym)
        if not candles: continue
        last_price = candles[-1]["close"]
        entry, direction, size_usd = pos["entry"], pos["direction"], pos["size_usd"]
        pnl_pct = (last_price - entry)/entry if direction == "long" else (entry - last_price)/entry
        gross   = size_usd * pnl_pct
        fee     = size_usd * TAKER_FEE_PCT / 100
        net_pnl = gross - fee
        balance[0] += size_usd + net_pnl
        all_trades.append({"symbol": sym, "direction": direction,
                           "entry": entry, "exit": last_price,
                           "pnl": net_pnl, "reason": "END", "bar": -1})

    # summary
    final_balance = balance[0]
    total_pnl     = final_balance - CAPITAL
    pnl_pct       = total_pnl / CAPITAL * 100
    n_trades      = len(all_trades)
    wins          = [t for t in all_trades if t["pnl"] > 0]
    losses        = [t for t in all_trades if t["pnl"] <= 0]
    win_rate      = len(wins) / n_trades * 100 if n_trades else 0

    print(f"\n{'-'*60}")
    print(f"  RESULTS -- {test_hours}h backtest on {', '.join(symbols)}")
    print(f"{'-'*60}")
    print(f"  Start: ${CAPITAL:>10,.4f}")
    print(f"  End:   ${final_balance:>10,.4f}")
    print(f"  P&L:   ${total_pnl:>+10,.4f}  ({pnl_pct:+.2f}%)")
    print(f"  Trades: {n_trades}  |  Win rate: {win_rate:.1f}%  ({len(wins)}W / {len(losses)}L)")

    if all_trades:
        avg_win  = np.mean([t["pnl"] for t in wins])  if wins   else 0
        avg_loss = np.mean([t["pnl"] for t in losses]) if losses else 0
        print(f"  Avg win: ${avg_win:+.4f}  |  Avg loss: ${avg_loss:+.4f}")

        by_reason = {}
        for t in all_trades:
            r = t["reason"]
            by_reason.setdefault(r, []).append(t["pnl"])
        print(f"\n  Close reasons:")
        for reason, pnls in sorted(by_reason.items()):
            avg = np.mean(pnls)
            print(f"    {reason:6s}: {len(pnls):3d} trades  avg ${avg:+.4f}")

        print(f"\n  Per-symbol:")
        by_sym = {}
        for t in all_trades:
            by_sym.setdefault(t["symbol"], []).append(t)
        for sym, ts in sorted(by_sym.items()):
            sym_pnl = sum(t["pnl"] for t in ts)
            sym_wr  = sum(1 for t in ts if t["pnl"] > 0) / len(ts) * 100
            longs   = sum(1 for t in ts if t["direction"] == "long")
            shorts  = sum(1 for t in ts if t["direction"] == "short")
            print(f"    {sym:6s}: {len(ts):3d} trades  P&L ${sym_pnl:+.4f}  "
                  f"WR {sym_wr:.0f}%  (L:{longs} S:{shorts})")

    print(f"{'='*60}\n")
    return all_trades, final_balance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours",   type=int,   default=3)
    parser.add_argument("--symbols", nargs="+",  default=SYMBOLS)
    args = parser.parse_args()

    os.chdir(os.path.dirname(__file__))
    run_backtest(args.symbols, args.hours)
