"""Statistical analysis of feature predictive power on Solana 1-min candles.

All indicator series are precomputed in ONE forward pass (O(n) total).
Each bar is then O(1) lookup — fast on 44k candles.

Outputs:
  1. Pearson correlation: each feature vs 15-bar forward return
  2. Win-rate tables by feature bucket (conditional probabilities)
  3. Volume spike analysis
  4. RSI extreme analysis (does oversold actually predict bounces?)

Usage:
    python analyze.py              # all symbols in data/
    python analyze.py JTO BONK
    python analyze.py --horizon 5
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WARM_UP  = 60


# ── data loading ──────────────────────────────────────────────────────────────

def _load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "close":  float(row["close"]),
                "volume": float(row.get("volume", 0)),
            })
    return rows


# ── math helpers ──────────────────────────────────────────────────────────────

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )
    return num / den if den else 0.0


# ── single-pass indicator computation ─────────────────────────────────────────

def _compute_all_series(candles):
    """
    Compute every indicator series in a single forward pass.
    Returns a dict of lists, each aligned to candle index.
    """
    n = len(candles)
    closes  = [c["close"]  for c in candles]
    volumes = [c["volume"] for c in candles]

    rsi_s      = [50.0] * n
    macd_s     = [0.0]  * n
    hist_s     = [0.0]  * n
    bb_pos_s   = [0.5]  * n
    stoch_s    = [50.0] * n
    mom_s      = [0.0]  * n
    vol_rat_s  = [1.0]  * n
    ema_spr_s  = [0.0]  * n
    z_rsi_s    = [0.0]  * n
    z_macd_s   = [0.0]  * n

    # ── EMA helpers (incremental) ────────────────────────────────────────
    def _ema_inc(prev, price, k):
        return (price - prev) * k + prev

    k5  = 2.0 / (5  + 1)
    k9  = 2.0 / (9  + 1)
    k12 = 2.0 / (12 + 1)
    k21 = 2.0 / (21 + 1)
    k26 = 2.0 / (26 + 1)
    k9s = 2.0 / (9  + 1)   # signal line

    ema5 = ema9 = ema12 = ema21 = ema26 = sig9 = closes[0]

    # ── RSI (Wilder) incremental ─────────────────────────────────────────
    rsi_period = 14
    avg_gain = avg_loss = 0.0
    rsi_ready = False

    # ── Bollinger ────────────────────────────────────────────────────────
    bb_period = 20

    # ── StochRSI buffers ─────────────────────────────────────────────────
    stoch_period = 14
    rsi_window   = []   # rolling RSI values for StochRSI

    # ── Volume rolling avg ───────────────────────────────────────────────
    vol_window = 20

    # ── Z-score rolling buffers ──────────────────────────────────────────
    z_win  = 50
    rsi_buf  = []
    macd_buf = []

    for i in range(1, n):
        p     = closes[i]
        p_prev = closes[i - 1]
        change = p - p_prev

        # EMA series
        ema5  = _ema_inc(ema5,  p, k5)
        ema9  = _ema_inc(ema9,  p, k9)
        ema12 = _ema_inc(ema12, p, k12)
        ema21 = _ema_inc(ema21, p, k21)
        ema26 = _ema_inc(ema26, p, k26)
        macd_line = ema12 - ema26
        sig9 = _ema_inc(sig9, macd_line, k9s)
        histogram = macd_line - sig9
        macd_s[i] = macd_line
        hist_s[i] = histogram

        # EMA spread
        ema_spr_s[i] = (ema5 - ema21) / p * 100 if p else 0

        # RSI (Wilder)
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if i < rsi_period:
            avg_gain += gain / rsi_period
            avg_loss += loss / rsi_period
        elif i == rsi_period:
            avg_gain += gain / rsi_period
            avg_loss += loss / rsi_period
            rsi_ready = True
        else:
            avg_gain = (avg_gain * (rsi_period - 1) + gain) / rsi_period
            avg_loss = (avg_loss * (rsi_period - 1) + loss) / rsi_period

        if rsi_ready and avg_loss > 0:
            rsi_val = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        elif rsi_ready:
            rsi_val = 100.0 if avg_gain > 0 else 50.0
        else:
            rsi_val = 50.0
        rsi_s[i] = rsi_val

        # Bollinger
        if i >= bb_period:
            win = closes[i - bb_period + 1: i + 1]
            mid = _mean(win)
            std = _std(win)
            upper = mid + 2 * std
            lower = mid - 2 * std
            if upper > lower:
                bb_pos_s[i] = max(0.0, min(1.0, (p - lower) / (upper - lower)))
            else:
                bb_pos_s[i] = 0.5

        # Momentum (5-bar)
        if i >= 5 and closes[i - 5] != 0:
            mom_s[i] = (p - closes[i - 5]) / closes[i - 5] * 100

        # Volume ratio
        if i >= vol_window:
            avg_vol = _mean(volumes[i - vol_window: i])
            vol_rat_s[i] = volumes[i] / avg_vol if avg_vol > 0 else 1.0

        # StochRSI (rolling RSI values)
        rsi_window.append(rsi_val)
        if len(rsi_window) > stoch_period:
            rsi_window.pop(0)
        if len(rsi_window) == stoch_period:
            lo, hi = min(rsi_window), max(rsi_window)
            stoch_s[i] = (rsi_val - lo) / (hi - lo) * 100 if hi > lo else 50.0

        # Z-scores (rolling buffers, O(1) per bar)
        rsi_buf.append(rsi_val)
        macd_buf.append(macd_line)
        if len(rsi_buf) > z_win + 1:
            rsi_buf.pop(0)
        if len(macd_buf) > z_win + 1:
            macd_buf.pop(0)
        if len(rsi_buf) > 2:
            m, s = _mean(rsi_buf[:-1]), _std(rsi_buf[:-1])
            z_rsi_s[i] = (rsi_val - m) / s if s > 0 else 0.0
        if len(macd_buf) > 2:
            m, s = _mean(macd_buf[:-1]), _std(macd_buf[:-1])
            z_macd_s[i] = (macd_line - m) / s if s > 0 else 0.0

    return {
        "rsi":        rsi_s,
        "macd_line":  macd_s,
        "histogram":  hist_s,
        "bb_pos":     bb_pos_s,
        "stoch":      stoch_s,
        "momentum":   mom_s,
        "vol_ratio":  vol_rat_s,
        "ema_spread": ema_spr_s,
        "z_rsi":      z_rsi_s,
        "z_macd":     z_macd_s,
    }


# ── labelling ─────────────────────────────────────────────────────────────────

def _build_labels(candles, horizon, fee_pct=0.5):
    """
    For each bar i, label = (forward_close - entry) / entry * 100 - fee_pct.
    Returns list aligned to candle index (None for last `horizon` bars).
    """
    closes = [c["close"] for c in candles]
    n = len(closes)
    labels = [None] * n
    for i in range(n - horizon):
        if closes[i] > 0:
            raw = (closes[i + horizon] - closes[i]) / closes[i] * 100
            labels[i] = raw - fee_pct
    return labels


# ── statistical analysis ──────────────────────────────────────────────────────

def _bucket_win_rate(feature_vals, outcomes, n_bins=8):
    if not feature_vals:
        return []
    fmin, fmax = min(feature_vals), max(feature_vals)
    if fmin == fmax:
        return []
    width = (fmax - fmin) / n_bins
    buckets = [[] for _ in range(n_bins)]
    for v, o in zip(feature_vals, outcomes):
        idx = min(int((v - fmin) / width), n_bins - 1)
        buckets[idx].append(o)
    results = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        lo = fmin + i * width
        hi = lo + width
        results.append({
            "range":    f"{lo:7.2f} to {hi:7.2f}",
            "count":    len(bucket),
            "win_rate": sum(1 for o in bucket if o > 0) / len(bucket),
            "avg_ret":  _mean(bucket),
        })
    return results


def _analyze_symbol(symbol, candles, horizon):
    series = _compute_all_series(candles)
    labels = _build_labels(candles, horizon)

    feat_names = list(series.keys())
    feat_vals  = {k: [] for k in feat_names}
    outcomes   = []

    for i in range(WARM_UP, len(candles)):
        if labels[i] is None:
            continue
        for k in feat_names:
            feat_vals[k].append(series[k][i])
        outcomes.append(labels[i])

    if len(outcomes) < 50:
        return {"symbol": symbol, "error": "too few samples"}

    total = len(outcomes)
    wins  = sum(1 for o in outcomes if o > 0)

    correlations = {k: _pearson(feat_vals[k], outcomes) for k in feat_names}

    bucket_tables = {}
    for f in ["rsi", "vol_ratio", "momentum", "ema_spread", "histogram", "z_rsi", "z_macd"]:
        bucket_tables[f] = _bucket_win_rate(feat_vals[f], outcomes)

    # Volume spike
    vol_hi = [o for v, o in zip(feat_vals["vol_ratio"], outcomes) if v > 2.0]
    vol_lo = [o for v, o in zip(feat_vals["vol_ratio"], outcomes) if v <= 1.0]

    # RSI extremes
    rsi_lo = [o for r, o in zip(feat_vals["rsi"], outcomes) if r < 30]
    rsi_hi = [o for r, o in zip(feat_vals["rsi"], outcomes) if r > 70]

    # Momentum extremes
    mom_vals = feat_vals["momentum"]
    mom_std  = _std(mom_vals)
    mom_hi   = [o for m, o in zip(mom_vals, outcomes) if m > mom_std]
    mom_lo   = [o for m, o in zip(mom_vals, outcomes) if m < -mom_std]

    def wr(lst):
        return sum(1 for o in lst if o > 0) / len(lst) if lst else 0.0

    return {
        "symbol":        symbol,
        "total":         total,
        "base_wr":       wins / total,
        "correlations":  correlations,
        "bucket_tables": bucket_tables,
        "vol_spike":     {"hi_wr": wr(vol_hi), "lo_wr": wr(vol_lo), "hi_n": len(vol_hi), "lo_n": len(vol_lo)},
        "rsi_extremes":  {"lo_wr": wr(rsi_lo), "hi_wr": wr(rsi_hi), "lo_n": len(rsi_lo), "hi_n": len(rsi_hi)},
        "mom_extremes":  {"hi_wr": wr(mom_hi), "lo_wr": wr(mom_lo), "hi_n": len(mom_hi), "lo_n": len(mom_lo)},
    }


# ── printing ──────────────────────────────────────────────────────────────────

def _print_results(results, horizon):
    fee = config.ROUND_TRIP_FEE_PCT
    print(f"\n{'='*68}")
    print(f"  FEATURE ANALYSIS  |  horizon={horizon} bars  |  fee={fee}% net")
    print(f"{'='*68}")

    for r in results:
        if "error" in r:
            print(f"\n{r['symbol']}: {r['error']}")
            continue
        bwr = r["base_wr"] * 100
        print(f"\n{r['symbol']}  ({r['total']} samples)  base win rate = {bwr:.1f}%")

        print(f"  PEARSON CORRELATION vs {horizon}-bar forward return:")
        corrs = sorted(r["correlations"].items(), key=lambda x: abs(x[1]), reverse=True)
        for feat, c in corrs:
            bar  = "#" * min(40, int(abs(c) * 200))
            sign = "+" if c >= 0 else "-"
            flag = "  <-- SIGNAL" if abs(c) > 0.05 else ("  <-- WEAK" if abs(c) > 0.02 else "  (noise)")
            print(f"    {feat:<12} {sign}{abs(c):.4f}  |{bar}{flag}")

        vs = r["vol_spike"]
        re = r["rsi_extremes"]
        me = r["mom_extremes"]
        print(f"  VOLUME:    vol>2x={vs['hi_wr']*100:.1f}% (n={vs['hi_n']})  "
              f"vol<=1x={vs['lo_wr']*100:.1f}% (n={vs['lo_n']})  "
              f"delta={( vs['hi_wr']-vs['lo_wr'])*100:+.1f}%")
        print(f"  RSI:       <30={re['lo_wr']*100:.1f}% (n={re['lo_n']})  "
              f">70={re['hi_wr']*100:.1f}% (n={re['hi_n']})  "
              f"base={bwr:.1f}%")
        print(f"  MOMENTUM:  >+1std={me['hi_wr']*100:.1f}% (n={me['hi_n']})  "
              f"<-1std={me['lo_wr']*100:.1f}% (n={me['lo_n']})")

        print(f"  WIN RATE BY RSI BUCKET:")
        for b in r["bucket_tables"].get("rsi", []):
            bar = "#" * int(b["win_rate"] * 40)
            print(f"    RSI {b['range']}  {b['win_rate']*100:5.1f}%  n={b['count']:5d}  |{bar}")

        print(f"  WIN RATE BY VOL_RATIO BUCKET:")
        for b in r["bucket_tables"].get("vol_ratio", []):
            bar = "#" * int(b["win_rate"] * 40)
            print(f"    vol {b['range']}  {b['win_rate']*100:5.1f}%  n={b['count']:5d}  |{bar}")

    # Cross-symbol summary
    valid = [r for r in results if "error" not in r]
    if not valid:
        return
    print(f"\n{'='*68}")
    print("  CROSS-SYMBOL SUMMARY")
    print(f"{'='*68}")
    print(f"  {'Sym':<6} {'BaseWR':>7} {'BestFeat':<14} {'Corr':>7}  {'VolDelta':>9}  {'RSI<30WR':>9}")
    print(f"  {'-'*60}")
    for r in valid:
        bf, bc = max(r["correlations"].items(), key=lambda x: abs(x[1]))
        vd = (r["vol_spike"]["hi_wr"] - r["vol_spike"]["lo_wr"]) * 100
        print(f"  {r['symbol']:<6} {r['base_wr']*100:>6.1f}%  {bf:<14} {bc:>+.4f}   "
              f"{vd:>+.1f}%      {r['rsi_extremes']['lo_wr']*100:>5.1f}%")

    print(f"\n  KEY:")
    print(f"  |corr| > 0.05  = real signal       |corr| < 0.02 = pure noise")
    print(f"  vol delta > +5% = volume filter adds edge")
    print(f"  RSI<30 WR > base WR = mean-reversion works for that token")
    print(f"  RSI<30 WR < base WR = mean-reversion FAILS (trend-following needed)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="*")
    parser.add_argument("--horizon", type=int, default=15)
    args = parser.parse_args()

    if args.symbols:
        symbols = [s.upper() for s in args.symbols]
    else:
        symbols = [f.replace("_1m.csv", "") for f in os.listdir(DATA_DIR)
                   if f.endswith("_1m.csv")] if os.path.isdir(DATA_DIR) else []

    if not symbols:
        print("No data files. Run fetch_history.py first.")
        sys.exit(1)

    results = []
    for sym in sorted(symbols):
        path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
        if not os.path.exists(path):
            print(f"  {sym}: missing")
            continue
        print(f"  Analysing {sym}...", end="", flush=True)
        candles = _load_csv(path)
        r = _analyze_symbol(sym, candles, args.horizon)
        results.append(r)
        print(f" {r.get('total', 0)} samples")

    if results:
        _print_results(results, args.horizon)


if __name__ == "__main__":
    main()
