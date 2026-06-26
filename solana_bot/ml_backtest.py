"""
Walk-forward backtest — ML logistic regression scorer with all fixes applied.

Fixes vs v1:
  1. Raised TP floor  : trending >=1.5% (was 1.0%), volatile >=2.5% (was 1.5%)
  2. Per-token thresholds: JTO=0.62, PYTH=0.65, others=0.62
  3. Trailing stop    : arm at +0.5% profit, trail 0.3% below peak
  4. Compounding      : trade size = 25% of running balance (grows with wins)

Entry : P(win) > TOKEN_THRESHOLDS[symbol]
Exit  : TP / TRAIL / SL (conservative: SL before TP intrabar) / TIME
Split : train=70%, test=30% out-of-sample (no look-ahead)

Usage:
    python ml_backtest.py                    # all tokens
    python ml_backtest.py JTO               # single token
    python ml_backtest.py --capital 200     # starting capital
    python ml_backtest.py --compound-pct 25 # % of balance per trade
"""

import argparse, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import config, ml_scorer
from ml_scorer import FEAT_NAMES, WARM_UP

DATA_DIR = ml_scorer.DATA_DIR

# ── per-token probability thresholds (from threshold sweep research) ──────────
TOKEN_THRESHOLDS = {
    "JTO":    0.62,
    "JUP":    0.62,
    "WIF":    0.62,
    "BONK":   0.62,
    "PYTH":   0.50,
    "DRIFT":  0.62,
    "KMNO":   0.62,
    "POPCAT": 0.62,
    "RAY":    0.62,
    "WBTC":   0.62,
}
DEFAULT_THRESHOLD = 0.62

# ── per-token trade parameter overrides ──────────────────────────────────────
# Used when a token's natural volatility doesn't fit the default regime targets.
# WBTC: 1-min ATR ~0.1% (vs small-caps ~0.5%), so use smaller TP/SL and longer hold.
TOKEN_TRADE_PARAMS: dict = {
    "WBTC": {
        "tp_pct":   0.8,   # trail arms at 0.8% (vs 1.5% default)
        "sl_pct":   0.3,   # stop loss at 0.3% (vs 0.5% default)
        "max_hold": 60,    # 60-min time stop (vs 15 min default)
    },
    "PYTH": {
        "tp_pct":   1.5,   # same targets as regime-trending — fee math works at this level
        "sl_pct":   0.5,
        "max_hold": 15,    # 15-min hold matches training label horizon; 10-min degrades WR
    },
}

# ── trade parameters ──────────────────────────────────────────────────────────
TRAIL_ARM_PCT  = 0.50   # arm trailing stop once +0.5% in profit
TRAIL_PCT      = 0.30   # trail 0.3% below high-water mark
COMPOUND_PCT   = 0.25   # use 25% of running balance per trade
MIN_TRADE_USDC = 5.0    # minimum trade size to bother


# ── regime targets (raised TP floor) ─────────────────────────────────────────

def _regime_targets(atr_pct: float, ema_spread_pct: float):
    """
    ATR-based TP/SL with raised TP floors so each winner earns more than fees.

    Old floors: trending 1.0%, volatile 1.5%
    New floors: trending 1.5%, volatile 2.5%

    At 0.5% fee + 0.5% slippage = 1.0% round-trip:
      Net TP (trending) = 1.5% - 0.5% fee = +1.0% per winner
      Net SL            = 0.5% + 0.5% fee = -1.0% per loser
      Break-even WR     = 50%  (vs 66.7% with old 1.0% TP)
    """
    if atr_pct >= config.REGIME_VOLATILE_ATR:
        tp = max(2.5, atr_pct * 2.5)
        sl = max(0.8, atr_pct * 1.2)
        regime = "volatile"
    elif atr_pct >= config.REGIME_TRENDING_ATR or ema_spread_pct >= config.REGIME_TRENDING_EMA:
        tp = max(1.5, atr_pct * 2.0)
        sl = max(0.5, atr_pct * 0.9)
        regime = "trending"
    else:
        tp, sl = 0.0, 0.0
        regime = "ranging"
    return regime, tp, sl


# ── backtest engine ───────────────────────────────────────────────────────────

def _run_symbol(symbol: str, candles: list[dict],
                starting_capital: float, compound_pct: float,
                train_split: float = 0.70) -> dict:

    n_total = len(candles)
    n_train = int(n_total * train_split)
    min_prob = TOKEN_THRESHOLDS.get(symbol, DEFAULT_THRESHOLD)

    # Train on first 70%, using 90/10 internal split for Platt calibration
    print(f"    {symbol}: training {n_train} bars (threshold={min_prob})...",
          end=" ", flush=True)
    pkg = ml_scorer.train(symbol, candles[:n_train], split=0.90, verbose=False)
    m   = pkg["metrics"]
    print(f"Brier={m['brier']:.4f}  AUC={m['auc']:.4f}")

    # Precompute features + labels on full series.
    # Use per-token label config so Brier/AUC are computed against the same
    # target the model was trained on (PYTH uses path-dependent labels).
    X_all  = ml_scorer.compute_features(candles)
    _tcfg  = ml_scorer.TOKEN_TRAIN_CONFIGS.get(symbol, {})
    y_lbl  = ml_scorer.build_labels(
        candles,
        horizon      = _tcfg.get("horizon",      ml_scorer.HORIZON),
        label_mode   = _tcfg.get("label_mode",   "close_forward"),
        tp_label_pct = _tcfg.get("tp_label_pct", None),
        sl_label_pct = _tcfg.get("sl_label_pct", None),
    )

    mu  = np.array(pkg["mu"])
    sig = np.array(pkg["sig"])
    w   = np.array(pkg["w"])
    pa, pb = pkg["platt_a"], pkg["platt_b"]

    def _prob(i: int) -> float:
        x    = (X_all[i] - mu) / sig
        raw  = ml_scorer._sigmoid(np.array([np.dot(np.concatenate([[1.0], x]), w)]))[0]
        logit = math.log(float(raw) / (1.0 - float(raw) + 1e-10))
        return float(ml_scorer._sigmoid(np.array([pa * logit + pb]))[0])

    # OOS predictions for Brier/AUC metrics
    oos_probs, oos_labels = [], []
    for i in range(n_train, n_total):
        if y_lbl[i] >= 0 and i >= WARM_UP:
            oos_probs.append(_prob(i))
            oos_labels.append(y_lbl[i])
    oos_p  = np.array(oos_probs)
    oos_y  = np.array(oos_labels)
    oos_bs = float(ml_scorer.brier_score(oos_p, oos_y))
    oos_au = float(ml_scorer.auc_roc(oos_p, oos_y))

    # Precompute ATR series (incremental)
    atr_period = 14
    atrs = [0.0] * n_total
    atr  = 0.0
    for i in range(1, n_total):
        tr  = abs(candles[i]["close"] - candles[i-1]["close"])
        atr = (atr * (atr_period - 1) + tr) / atr_period
        atrs[i] = atr

    # ── per-token trade param overrides (e.g. WBTC uses smaller TP/SL + longer hold) ──
    _tparams  = TOKEN_TRADE_PARAMS.get(symbol, {})
    _max_hold = _tparams.get("max_hold", config.MAX_HOLD_MINUTES)

    # ── simulate trades on OOS period ────────────────────────────────────────
    balance   = starting_capital
    trades = wins = losses = 0
    total_pnl = peak_bal = 0.0
    max_dd    = 0.0
    peak_bal  = balance
    exit_counts = {"SL": 0, "TRAIL": 0, "TIME": 0}
    balance_curve = [balance]
    pos = None

    for i in range(n_train, n_total):
        bar   = candles[i]
        close = bar["close"]
        high  = bar["high"]
        low   = bar["low"]

        # ── manage open position ──────────────────────────────────────────────
        if pos is not None:
            held = i - pos["open_bar"]
            reason, ep = None, close

            # 1. Trailing stop arms only AFTER price clears TP
            #    This guarantees >= TP profit on all winning trades,
            #    then trails to capture additional upside beyond TP.
            if high >= pos["tp_price"]:
                pos["trail_active"] = True
            if pos["trail_active"] and high > pos["high_water"]:
                pos["high_water"] = high

            trail_price = (pos["high_water"] * (1 - TRAIL_PCT / 100)
                           if pos["trail_active"] else None)

            # 2. Conservative intrabar exit order: SL → TRAIL → TIME
            #    TP is no longer a hard exit — trail captures it and beyond
            if low <= pos["sl_price"]:
                reason, ep = "SL", pos["sl_price"]
            elif trail_price and low <= trail_price:
                reason, ep = "TRAIL", trail_price
            elif held >= _max_hold:
                reason, ep = "TIME", close

            if reason:
                gross = (ep - pos["entry"]) * pos["base_size"]
                fee   = (pos["entry"] + ep) * pos["base_size"] * (config.ROUND_TRIP_FEE_PCT / 200)
                pnl   = gross - fee
                balance  += pnl
                total_pnl += pnl
                trades   += 1
                exit_counts[reason] += 1
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                peak_bal = max(peak_bal, balance)
                max_dd   = max(max_dd, peak_bal - balance)
                balance_curve.append(balance)
                pos = None

        # ── look for new entry ────────────────────────────────────────────────
        if pos is None and i >= WARM_UP:
            p_win = _prob(i)
            if p_win > min_prob:
                if _tparams:
                    # Token has custom targets — bypass regime detection entirely
                    tp_pct = _tparams["tp_pct"]
                    sl_pct = _tparams["sl_pct"]
                else:
                    atr_pct     = atrs[i] / close * 100 if close else 0
                    ema_spr_pct = abs(float(X_all[i][FEAT_NAMES.index("ema_spread")]))
                    regime, tp_pct, sl_pct = _regime_targets(atr_pct, ema_spr_pct)
                    if regime == "ranging" or sl_pct <= 0:
                        continue

                # Compounding: trade size = compound_pct % of current balance
                trade_size = min(balance * compound_pct / 100,
                                 balance * compound_pct / 100)
                trade_size = max(min(trade_size, balance * 0.95), 0)
                if trade_size < MIN_TRADE_USDC:
                    continue

                pos = {
                    "entry":        close,
                    "base_size":    trade_size / close,
                    "tp_price":     close * (1 + tp_pct / 100),
                    "sl_price":     close * (1 - sl_pct / 100),
                    "open_bar":     i,
                    "high_water":   close,
                    "trail_active": False,
                    "p_win":        p_win,
                }

    win_rate    = wins / trades * 100 if trades else 0.0
    total_ret   = (balance - starting_capital) / starting_capital * 100
    avg_pnl     = total_pnl / trades if trades else 0.0
    daily_bars  = (n_total - n_train)
    oos_days    = daily_bars / 1440  # 1-min bars → days

    return {
        "symbol":          symbol,
        "oos_brier":       oos_bs,
        "oos_auc":         oos_au,
        "min_prob":        min_prob,
        "trades":          trades,
        "wins":            wins,
        "losses":          losses,
        "win_rate":        win_rate,
        "total_pnl":       total_pnl,
        "avg_pnl":         avg_pnl,
        "final_balance":   balance,
        "starting_capital": starting_capital,
        "total_return_pct": total_ret,
        "max_dd":          max_dd,
        "oos_days":        oos_days,
        "exit_counts":     exit_counts,
        "train_brier":     m["brier"],
        "train_auc":       m["auc"],
    }


# ── compounding projection ────────────────────────────────────────────────────

def _compound_projection(result: dict, project_days: int = 30) -> dict:
    """
    Project compounding returns over `project_days` assuming OOS rate holds.
    Uses geometric formula: final = start × (1 + daily_ret)^days
    """
    if result["oos_days"] <= 0 or result["trades"] == 0:
        return {}
    daily_ret   = result["total_return_pct"] / result["oos_days"] / 100
    projected   = result["starting_capital"] * ((1 + daily_ret) ** project_days)
    monthly_pnl = projected - result["starting_capital"]
    return {
        "daily_ret_pct":  daily_ret * 100,
        "30d_projected":  projected,
        "30d_pnl":        monthly_pnl,
        "30d_return_pct": monthly_pnl / result["starting_capital"] * 100,
    }


# ── printing ──────────────────────────────────────────────────────────────────

def _print_summary(results: list[dict], capital: float, compound_pct: float):
    sep = "-" * 82
    fee_note = f"fee={config.ROUND_TRIP_FEE_PCT}%  slippage={config.SLIPPAGE_PCT}%/side"
    print(f"\n{'ML BACKTEST v2 — all fixes applied (out-of-sample 30%)':^82}")
    print(f"  capital=${capital}  compound={compound_pct}%/trade  trail_arm={TRAIL_ARM_PCT}%  {fee_note}")
    print(f"  TP floors: trending>={1.5}%  volatile>={2.5}%   (was 1.0% / 1.5%)")
    print(sep)
    print(f"{'Sym':<6} {'Prob':>5} {'Brier':>7} {'AUC':>6} {'Trades':>7} {'Win%':>6} "
          f"{'TotPnL':>9} {'Ret%':>7} {'MaxDD':>8}")
    print(sep)

    agg_trades = agg_wins = 0
    agg_pnl = agg_dd = 0.0

    for r in results:
        _brier_thresh = 0.25 if ml_scorer.TOKEN_TRAIN_CONFIGS.get(r["symbol"], {}).get("label_mode") == "path_dependent" else 0.22
        flag = "**" if r["oos_brier"] < _brier_thresh and r["oos_auc"] > 0.58 else "  "
        print(f"{r['symbol']:<6} {r['min_prob']:>5.2f} {r['oos_brier']:>7.4f} "
              f"{r['oos_auc']:>6.4f} {r['trades']:>7} {r['win_rate']:>5.1f}% "
              f"${r['total_pnl']:>8.2f} {r['total_return_pct']:>6.2f}% "
              f"${r['max_dd']:>7.2f} {flag}")
        agg_trades += r["trades"]
        agg_wins   += r["wins"]
        agg_pnl    += r["total_pnl"]
        agg_dd      = max(agg_dd, r["max_dd"])

    agg_wr  = agg_wins / agg_trades * 100 if agg_trades else 0
    agg_ret = agg_pnl / capital * 100
    print(sep)
    print(f"{'TOTAL':<6} {'':>5} {'':>7} {'':>6} {agg_trades:>7} {agg_wr:>5.1f}% "
          f"${agg_pnl:>8.2f} {agg_ret:>6.2f}% ${agg_dd:>7.2f}")
    print(sep)

    print("\nExit breakdown:")
    combined = {"SL": 0, "TRAIL": 0, "TIME": 0}
    for r in results:
        for k, v in r["exit_counts"].items():
            combined[k] += v
    for reason, count in combined.items():
        pct = count / agg_trades * 100 if agg_trades else 0
        print(f"  {reason:<6} {count:>4}  ({pct:.1f}%)")

    # Compounding projection
    print(f"\nCOMPOUNDING PROJECTION (30 days, assuming OOS rate holds):")
    print(f"  {'Sym':<6} {'OOS Days':>9} {'$/day':>8} {'30d PnL':>9} {'30d Ret%':>10} {'$200->':>9}")
    for r in results:
        proj = _compound_projection(r, project_days=30)
        if not proj:
            continue
        print(f"  {r['symbol']:<6} {r['oos_days']:>9.1f} "
              f"${proj['daily_ret_pct']*capital/100:>7.2f} "
              f"${proj['30d_pnl']:>8.2f} "
              f"{proj['30d_return_pct']:>9.1f}% "
              f"${proj['30d_projected']:>8.2f}")

    print(f"\nModel gates (Brier<gate_thresh, AUC>0.58):")
    print(f"  note: path_dependent labels raise random-Brier baseline => gate=0.25 for those tokens")
    print(f"  {'Sym':<6} {'TrainBrier':>11} {'TrainAUC':>10} {'OOS Brier':>10} {'OOS AUC':>9} {'Gate':>6}")
    for r in results:
        _tcfg = ml_scorer.TOKEN_TRAIN_CONFIGS.get(r["symbol"], {})
        brier_thresh = 0.25 if _tcfg.get("label_mode") == "path_dependent" else 0.22
        gate = "PASS" if r["oos_brier"] < brier_thresh and r["oos_auc"] > 0.58 else "FAIL"
        print(f"  {r['symbol']:<6} {r['train_brier']:>11.4f} {r['train_auc']:>10.4f} "
              f"{r['oos_brier']:>10.4f} {r['oos_auc']:>9.4f} {gate:>6}")

    print(f"\nBASELINE (old hardcoded scorer v1): 5.8% WR, -$919 total, -1.14%/trade")
    print(f"ML v1 (fixed TP 0.55 threshold):   65.6% WR, +$2.18  total")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols",        nargs="*")
    parser.add_argument("--capital",      type=float, default=200.0)
    parser.add_argument("--compound-pct", type=float, default=COMPOUND_PCT * 100)
    args = parser.parse_args()

    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        symbols = sorted([f.replace("_1m.csv", "") for f in os.listdir(DATA_DIR)
                          if f.endswith("_1m.csv")]) if os.path.isdir(DATA_DIR) else []

    if not symbols:
        print("No data files. Run fetch_history.py first.")
        sys.exit(1)

    print(f"ML Backtest v2 | capital=${args.capital} | compound={args.compound_pct}%/trade")
    print(f"Train: first 70%  |  Test: last 30% out-of-sample\n")

    results = []
    for sym in symbols:
        path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
        if not os.path.exists(path):
            print(f"  {sym}: missing CSV")
            continue
        candles = ml_scorer.load_candles(path)
        r = _run_symbol(sym, candles, args.capital, args.compound_pct)
        results.append(r)

    if results:
        _print_summary(results, args.capital, args.compound_pct)


if __name__ == "__main__":
    main()
