"""
Per-token logistic regression scorer — pure math, no hardcoded thresholds.

Features (11 per bar, all close-price based — identical between CSV training and live feed):
  rsi        Wilder RSI-14
  macd_line  EMA12 - EMA26
  histogram  MACD line - signal-9
  bb_pos     Bollinger position 0-1  (where is price in the band?)
  stoch      StochRSI 0-100
  body_ratio (close-open)/(high-low)  candle buying pressure
  ema_spread (EMA5-EMA21)/close %   trend strength
  rsi_roc    RSI change over 5 bars  (RSI momentum, not RSI level)
  htf_spread 15-min EMA5-EMA21 trend (higher-timeframe filter)
  mom3       3-bar short-term momentum
  bb_breakout signed BB band extension

  Volume features (vrsi, vol_ratio, vwap_dev, rsi_x_vol, volume_quality) were removed:
  the live CoinGecko price feed has no volume data, so those features were always 0
  in live mode, causing systematic model miscalibration.

Model: Logistic regression with L2 regularisation, trained per token.
  Loss = -Σ[y·log(p) + (1-y)·log(1-p)] + λ·Σ(w²)
  Solved with numpy gradient descent (fast on 44k samples).

Validation: Brier score + AUC-ROC on 30% hold-out set.
  Brier < 0.20 = better than random (random = 0.25)
  AUC  > 0.60  = model has ranking power

Usage:
    from ml_scorer import train_all, predict
    train_all()          # trains + saves weights for all tokens in data/
    p = predict("JUP", candles_ohlcv)  # returns P(win) 0-1
"""

import csv, json, math, os, sys
import numpy as np

DATA_DIR    = os.path.join(os.path.dirname(__file__), "data")
WEIGHTS_DIR = os.path.join(DATA_DIR, "weights")

FEAT_VERSION = 2  # bump when feature definitions change; predict() rejects older weights
WARM_UP  = 100   # bars needed before features are stable
HORIZON  = 15    # forward bars used for label
FEE_PCT  = 0.50  # round-trip fee deducted from label
LAMBDA   = 0.01  # L2 regularisation
EPOCHS   = 400   # gradient descent steps
LR       = 0.10  # learning rate
SPLIT    = 0.70  # train/test fraction
MIN_PROB = 0.55  # P(win) threshold to fire BUY

FEAT_NAMES = [
    "rsi", "macd_line", "histogram", "bb_pos", "stoch",
    "body_ratio", "ema_spread", "rsi_roc", "htf_spread",
    "mom3", "bb_breakout",
    "ret_1", "ret_5", "ret_10", "arima_res",
]
N_FEAT = len(FEAT_NAMES)

# Per-token training overrides.
# PYTH uses path-dependent labels: y=1 only if TP (1.5%) is hit BEFORE SL (0.5%)
# or timeout in 20 bars. This mirrors the actual backtest trade outcome exactly.
# ~30-35% of bars will be labeled positive (vs 60-70% with max-high), so the model
# only fires when it has genuine breakout confidence.
TOKEN_TRAIN_CONFIGS: dict = {
    "PYTH": {
        "label_mode":   "path_dependent",
        "tp_label_pct": 1.5,
        "sl_label_pct": 0.5,
        "horizon":      20,
    },
    # WBTC moves ~0.1% per 1-min bar — max_high labels give broader signal coverage
    # (path_dependent max prob ~0.45 never reaches threshold; max_high reaches ~0.57).
    "WBTC": {
        "label_mode":   "max_high",
        "tp_label_pct": 0.8,
        "horizon":      60,
    },
    # SHORT direction models — label=1 when price FALLS TP% before rising SL%
    "PYTH_SHORT": {
        "label_mode":   "path_dependent_short",
        "tp_label_pct": 1.5,
        "sl_label_pct": 0.5,
        "horizon":      20,
    },
}


# ── data loading ──────────────────────────────────────────────────────────────

def load_candles(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "open":   float(row.get("open",  row["close"])),
                "high":   float(row.get("high",  row["close"])),
                "low":    float(row.get("low",   row["close"])),
                "close":  float(row["close"]),
                "volume": float(row.get("volume", 0)),
            })
    return rows


# ── incremental indicator series (single forward pass, O(n)) ─────────────────

def _ema_k(period): return 2.0 / (period + 1)


def _ar2_residual(closes: np.ndarray) -> float:
    """AR(2) residual via Yule-Walker on percentage returns, normalized by vol.

    Uses percentage returns (not absolute price diffs) so the Yule-Walker
    denominator stays well above 1e-12 even for low-price tokens like PYTH
    (absolute diffs ~0.00007 would make denom ~2e-17, always triggering early exit).
    """
    if len(closes) < 10:
        return 0.0
    segment = closes[-50:] if len(closes) >= 50 else closes
    prices = segment[:-1]
    if np.any(prices == 0):
        return 0.0
    diff = np.diff(segment) / prices * 100.0   # percentage returns
    if len(diff) < 4:
        return 0.0
    c0 = float(np.dot(diff, diff)) / len(diff)
    c1 = float(np.dot(diff[:-1], diff[1:])) / (len(diff) - 1)
    c2 = float(np.dot(diff[:-2], diff[2:])) / (len(diff) - 2)
    denom = c0 * c0 - c1 * c1
    if abs(denom) < 1e-12:
        return 0.0
    ar1 = (c1 * c0 - c2 * c1) / denom
    ar2 = (c2 * c0 - c1 * c1) / denom
    predicted = ar1 * diff[-1] + ar2 * diff[-2]
    residual = diff[-1] - predicted
    vol = float(np.std(diff))
    return residual / vol if vol > 0 else 0.0


def compute_features(candles: list[dict]) -> np.ndarray:
    """
    Compute all 15 features for every bar in candles.
    Returns ndarray shape (n_bars, N_FEAT), row-aligned with candles.
    """
    n = len(candles)
    X = np.zeros((n, N_FEAT))

    closes  = np.array([c["close"]  for c in candles])
    opens   = np.array([c["open"]   for c in candles])
    highs   = np.array([c["high"]   for c in candles])
    lows    = np.array([c["low"]    for c in candles])

    k5, k9, k12, k21, k26, k9s = (_ema_k(p) for p in (5, 9, 12, 21, 26, 9))

    ema5 = ema9 = ema12 = ema21 = ema26 = sig = closes[0]
    ema5_15 = ema21_15 = closes[0]          # 15-min HTF EMAs

    # RSI (Wilder)
    rsi_period = 14
    avg_gain = avg_loss = 0.0
    rsi_vals = np.full(n, 50.0)

    # StochRSI
    rsi_ring = []

    # Bollinger bands window
    BB_W = 20

    # HTF (15-min) state
    htf_bar_prev = -1
    htf_closes_buf = []

    # Persistent BB values (needed for bb_breakout across iterations)
    bb_mid_val = bb_upper_val = bb_lower_val = closes[0]

    for i in range(1, n):
        p      = closes[i]
        p_prev = closes[i - 1]
        change = p - p_prev

        # ── EMAs ────────────────────────────────────────────────────────────
        ema5  = (p - ema5)  * k5  + ema5
        ema9  = (p - ema9)  * k9  + ema9
        ema12 = (p - ema12) * k12 + ema12
        ema21 = (p - ema21) * k21 + ema21
        ema26 = (p - ema26) * k26 + ema26
        macd = ema12 - ema26
        sig  = (macd - sig) * k9s + sig
        hist = macd - sig

        # ── RSI (Wilder smoothing) ───────────────────────────────────────────
        g = max(change, 0.0)
        l = max(-change, 0.0)
        if i <= rsi_period:
            avg_gain += g / rsi_period
            avg_loss += l / rsi_period
            rsi = 50.0
        else:
            avg_gain = (avg_gain * (rsi_period - 1) + g) / rsi_period
            avg_loss = (avg_loss * (rsi_period - 1) + l) / rsi_period
            rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) if avg_loss > 0 else (100.0 if avg_gain > 0 else 50.0)
        rsi_vals[i] = rsi

        # ── StochRSI ─────────────────────────────────────────────────────────
        rsi_ring.append(rsi)
        if len(rsi_ring) > rsi_period:
            rsi_ring.pop(0)
        if len(rsi_ring) == rsi_period:
            lo, hi = min(rsi_ring), max(rsi_ring)
            stoch = (rsi - lo) / (hi - lo) * 100 if hi > lo else 50.0
        else:
            stoch = 50.0

        # ── Bollinger bands ──────────────────────────────────────────────────
        if i >= BB_W:
            win = closes[i - BB_W + 1: i + 1]
            bb_mid_val = win.mean()
            std = win.std()
            bb_upper_val = bb_mid_val + 2 * std
            bb_lower_val = bb_mid_val - 2 * std
            bb_pos = (float(np.clip((p - bb_lower_val) / (bb_upper_val - bb_lower_val), 0, 1))
                      if bb_upper_val > bb_lower_val else 0.5)
        else:
            bb_pos = 0.5

        # ── Body ratio (candle buying pressure) ──────────────────────────────
        rng = highs[i] - lows[i]
        body_ratio = (p - opens[i]) / rng if rng > 1e-10 else 0.0

        # ── EMA spread ───────────────────────────────────────────────────────
        ema_spread = (ema5 - ema21) / p * 100 if p else 0.0

        # ── RSI rate of change ────────────────────────────────────────────────
        rsi_roc = rsi_vals[i] - rsi_vals[max(0, i - 5)]

        # ── Higher-timeframe (15-min) EMA spread ─────────────────────────────
        htf_bar = i // 15
        if htf_bar != htf_bar_prev:
            htf_closes_buf.append(p)
            if len(htf_closes_buf) > 1:
                ema5_15  = (p - ema5_15)  * _ema_k(5)  + ema5_15
                ema21_15 = (p - ema21_15) * _ema_k(21) + ema21_15
            htf_bar_prev = htf_bar
        htf_spread = (ema5_15 - ema21_15) / p * 100 if p else 0.0

        # ── NEW breakout features ─────────────────────────────────────────────
        # 3-bar short-term momentum: positive = accelerating up into entry
        p3 = closes[max(0, i - 3)]
        mom3 = (p - p3) / p3 * 100 if p3 > 0 else 0.0

        # Signed BB breakout: how far price has extended OUTSIDE the bands
        # Positive = above upper band (breakout up), negative = below lower band
        if bb_upper_val > bb_lower_val:
            half_band = (bb_upper_val - bb_mid_val) + 1e-10
            if p > bb_upper_val:
                bb_breakout = (p - bb_upper_val) / half_band
            elif p < bb_lower_val:
                bb_breakout = -(bb_lower_val - p) / half_band
            else:
                bb_breakout = 0.0
        else:
            bb_breakout = 0.0

        # ── Lagged returns ────────────────────────────────────────────────────
        ret_1  = (closes[i] - closes[i - 1])           / closes[i - 1] * 100 if closes[i - 1] > 0 else 0.0
        ret_5  = (closes[i] - closes[max(0, i - 5)])   / closes[max(0, i - 5)] * 100 if closes[max(0, i - 5)] > 0 else 0.0
        ret_10 = (closes[i] - closes[max(0, i - 10)])  / closes[max(0, i - 10)] * 100 if closes[max(0, i - 10)] > 0 else 0.0

        # ── AR(2) residual (ARIMA hybrid feature) ─────────────────────────────
        arima_res = _ar2_residual(closes[:i + 1])

        X[i] = [
            rsi, macd, hist, bb_pos, stoch,
            body_ratio, ema_spread, rsi_roc, htf_spread,
            mom3, bb_breakout,
            ret_1, ret_5, ret_10, arima_res,
        ]

    return X


# ── labels ────────────────────────────────────────────────────────────────────

def build_labels(candles: list[dict], horizon: int = HORIZON,
                 fee_pct: float = FEE_PCT,
                 use_max_high: bool = False,
                 tp_label_pct: float | None = None,
                 label_mode: str = "close_forward",
                 sl_label_pct: float | None = None) -> np.ndarray:
    """
    y[i] = 1 if the trade at bar i would be profitable, else 0.
    Last `horizon` bars have y = -1 (unknown — excluded from training).

    label_mode="close_forward" (default):
        y[i] = 1 if (close[i+horizon] - close[i]) / close[i] > fee_pct%

    label_mode="max_high":
        y[i] = 1 if max(high[i+1:i+horizon+1]) / close[i] - 1 > tp_label_pct%

    label_mode="path_dependent" (PYTH):
        Simulate the actual trade: scan bars until TP or SL is hit.
        y[i] = 1 if TP (tp_label_pct%) is hit before SL (sl_label_pct%) or horizon.
        This mirrors exactly what the trailing-stop backtest does — strongest signal quality.
    """
    closes = np.array([c["close"] for c in candles])
    highs  = np.array([c["high"]  for c in candles])
    lows   = np.array([c["low"]   for c in candles])
    n      = len(closes)
    y      = np.full(n, -1, dtype=float)

    if label_mode == "path_dependent":
        tp_frac = (tp_label_pct or fee_pct) / 100.0
        sl_frac = (sl_label_pct or fee_pct) / 100.0
        for i in range(n - 1):
            if closes[i] <= 0:
                continue
            tp_price = closes[i] * (1.0 + tp_frac)
            sl_price = closes[i] * (1.0 - sl_frac)
            y[i] = 0.0   # default: loss / timeout
            for j in range(i + 1, min(i + horizon + 1, n)):
                if highs[j] >= tp_price:
                    y[i] = 1.0
                    break
                if lows[j] <= sl_price:
                    break   # SL hit → stays 0

    elif label_mode == "path_dependent_short":
        # Mirror of path_dependent but for SHORT direction:
        # y=1 when price FALLS tp_label_pct% before rising sl_label_pct%
        tp_frac = (tp_label_pct or fee_pct) / 100.0
        sl_frac = (sl_label_pct or fee_pct) / 100.0
        for i in range(n - 1):
            if closes[i] <= 0:
                continue
            tp_price = closes[i] * (1.0 - tp_frac)   # TP is BELOW entry
            sl_price = closes[i] * (1.0 + sl_frac)   # SL is ABOVE entry
            y[i] = 0.0
            for j in range(i + 1, min(i + horizon + 1, n)):
                if lows[j] <= tp_price:               # price fell to TP → win
                    y[i] = 1.0
                    break
                if highs[j] >= sl_price:              # price rose to SL → loss
                    break

    elif label_mode == "max_high" and tp_label_pct is not None:
        threshold = tp_label_pct / 100.0
        for i in range(n - horizon):
            if closes[i] > 0:
                max_h = highs[i + 1: i + horizon + 1].max()
                y[i]  = 1.0 if (max_h / closes[i] - 1.0) > threshold else 0.0

    else:  # close_forward (default)
        for i in range(n - horizon):
            if closes[i] > 0:
                fwd  = (closes[i + horizon] - closes[i]) / closes[i] * 100
                y[i] = 1.0 if fwd > fee_pct else 0.0

    return y


# ── logistic regression ───────────────────────────────────────────────────────

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _train(X: np.ndarray, y: np.ndarray,
           lam: float = LAMBDA, lr: float = LR, epochs: int = EPOCHS) -> np.ndarray:
    """
    Train logistic regression with L2 regularisation.
    Prepends bias column to X.
    Returns weight vector w of length (n_features + 1).

    Loss = -mean[y·log(p) + (1-y)·log(1-p)] + λ·||w||²
    ∂Loss/∂w = (1/n)·Xᵀ(p-y) + 2λ·w   (bias not regularised)
    """
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])   # prepend bias
    w  = np.zeros(Xb.shape[1])

    reg_mask = np.ones_like(w)
    reg_mask[0] = 0.0   # don't regularise bias

    for _ in range(epochs):
        p    = _sigmoid(Xb @ w)
        grad = (Xb.T @ (p - y)) / n + 2 * lam * reg_mask * w
        w   -= lr * grad

    return w


def _predict_proba(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xb = np.hstack([np.ones((len(X), 1)), X])
    return _sigmoid(Xb @ w)


# ── calibration (Platt scaling) ───────────────────────────────────────────────

def _platt_scale(raw_logits: np.ndarray, y: np.ndarray):
    """
    Fit a and b such that P_cal = sigmoid(a·logit + b) minimises log-loss
    on the calibration set. Uses simple gradient descent.
    """
    a, b = 1.0, 0.0
    lr = 0.01
    for _ in range(500):
        p    = _sigmoid(a * raw_logits + b)
        err  = p - y
        da   = (err * raw_logits).mean()
        db   = err.mean()
        a   -= lr * da
        b   -= lr * db
    return float(a), float(b)


# ── validation metrics ────────────────────────────────────────────────────────

def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """mean((p - y)²). Target < 0.20. Random baseline = 0.25."""
    return float(np.mean((probs - labels) ** 2))


def auc_roc(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    AUC = P(model ranks a win above a loss).
    Computed exactly via rank sum (Wilcoxon). O(n log n).
    """
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return 0.5
    pos_scores = probs[pos_idx]
    neg_scores = probs[neg_idx]
    # Count pairs where positive score > negative score
    # Efficient: sort negatives, use searchsorted
    neg_sorted = np.sort(neg_scores)
    wins  = np.searchsorted(neg_sorted, pos_scores, side="left").sum()
    ties  = (np.searchsorted(neg_sorted, pos_scores, side="right")
             - np.searchsorted(neg_sorted, pos_scores, side="left")).sum()
    total = len(pos_scores) * len(neg_scores)
    return float((wins + 0.5 * ties) / total)


# ── train + save / load weights ───────────────────────────────────────────────

def _weights_path(symbol: str) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    return os.path.join(WEIGHTS_DIR, f"{symbol}_lr_weights.json")


def train(symbol: str, candles: list[dict], split: float = SPLIT,
          verbose: bool = True) -> dict:
    """
    Train logistic regression on first `split`% of candles.
    Validate on remaining (1-split)%.
    Saves weights + normalisation stats + Platt params to JSON.
    Returns metrics dict.

    Per-token overrides (TOKEN_TRAIN_CONFIGS) are applied automatically:
      PYTH uses max-high forward labels so the model predicts "will price REACH
      the TP high-water" rather than "will close be higher after N bars".
    """
    cfg          = TOKEN_TRAIN_CONFIGS.get(symbol, {})
    label_mode   = cfg.get("label_mode",   "close_forward")
    tp_label_pct = cfg.get("tp_label_pct", None)
    sl_label_pct = cfg.get("sl_label_pct", None)
    horizon      = cfg.get("horizon",      HORIZON)

    X_all = compute_features(candles)
    y_all = build_labels(candles, horizon=horizon,
                         label_mode=label_mode,
                         tp_label_pct=tp_label_pct,
                         sl_label_pct=sl_label_pct)

    # Valid rows only (after warm-up, labels known)
    mask = (np.arange(len(y_all)) >= WARM_UP) & (y_all >= 0)
    idx  = np.where(mask)[0]
    X    = X_all[idx]
    y    = y_all[idx]

    n_train = int(len(idx) * split)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_te, y_te = X[n_train:], y[n_train:]

    # Normalise (z-score) using TRAINING stats only
    mu  = X_tr.mean(axis=0)
    sig = X_tr.std(axis=0) + 1e-8
    X_tr_n = (X_tr - mu) / sig
    X_te_n = (X_te - mu) / sig

    # Train
    w = _train(X_tr_n, y_tr)

    # Raw logits on calibration set (last 10% of train) for Platt scaling
    cal_start = int(n_train * 0.9)
    X_cal_n = (X[cal_start:n_train] - mu) / sig
    y_cal   = y[cal_start:n_train]
    raw_cal = _sigmoid(np.hstack([np.ones((len(X_cal_n), 1)), X_cal_n]) @ w)
    logits_cal = np.log(raw_cal / (1 - raw_cal + 1e-10))
    platt_a, platt_b = _platt_scale(logits_cal, y_cal)

    # Evaluate on test set
    raw_te   = _predict_proba(w, X_te_n)
    logit_te = np.log(raw_te / (1 - raw_te + 1e-10))
    cal_te   = _sigmoid(platt_a * logit_te + platt_b)

    bs   = brier_score(cal_te, y_te)
    auc  = auc_roc(cal_te, y_te)
    wr   = float((cal_te[y_te == 1] > MIN_PROB).mean()) if (y_te == 1).any() else 0.0
    base = float(y_te.mean())

    if verbose:
        print(f"    {symbol}: Brier={bs:.4f}  AUC={auc:.4f}  "
              f"base_wr={base*100:.1f}%  train_n={n_train}  test_n={len(y_te)}")

    # Save
    pkg = {
        "symbol":       symbol,
        "feat_version": FEAT_VERSION,
        "mu":           mu.tolist(),
        "sig":          sig.tolist(),
        "w":            w.tolist(),
        "platt_a":      platt_a,
        "platt_b":      platt_b,
        "feat_names":   FEAT_NAMES,
        "n_feat":       N_FEAT,
        "train_config": cfg,
        "metrics": {"brier": bs, "auc": auc, "base_wr": base, "test_n": len(y_te)},
    }
    with open(_weights_path(symbol), "w") as f:
        json.dump(pkg, f, indent=2)

    return pkg


def train_all(verbose: bool = True) -> list[dict]:
    """Train logistic regression for every token that has a CSV in data/."""
    symbols = [f.replace("_1m.csv", "") for f in os.listdir(DATA_DIR)
               if f.endswith("_1m.csv")]
    results = []
    for sym in sorted(symbols):
        path = os.path.join(DATA_DIR, f"{sym}_1m.csv")
        if verbose:
            print(f"  Training {sym}...", end=" ", flush=True)
        candles = load_candles(path)
        r = train(sym, candles, verbose=verbose)
        results.append(r)
    return results


def load_weights(symbol: str) -> dict | None:
    path = _weights_path(symbol)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        pkg = json.load(f)
    if pkg.get("feat_version", 1) != FEAT_VERSION:
        return None   # stale weights from an older feature set — caller must retrain
    return pkg


# ── live prediction ───────────────────────────────────────────────────────────

def predict(symbol: str, candles: list[dict]) -> float | None:
    """
    Return calibrated P(win) for the LATEST bar in candles.
    Returns None if weights not trained or not enough history.
    """
    pkg = load_weights(symbol)
    if pkg is None:
        return None
    if len(candles) < WARM_UP:
        return None

    X_all = compute_features(candles)
    x = X_all[-1]   # latest bar features

    mu  = np.array(pkg["mu"])
    sig = np.array(pkg["sig"])
    w   = np.array(pkg["w"])

    x_n  = (x - mu) / sig
    raw  = _sigmoid(np.dot(np.concatenate([[1.0], x_n]), w))
    logit = math.log(raw / (1 - raw + 1e-10))
    return float(_sigmoid(np.array([pkg["platt_a"] * logit + pkg["platt_b"]]))[0])


# ── SHORT direction model (separate weights file) ─────────────────────────────

def _weights_path_short(symbol: str) -> str:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    return os.path.join(WEIGHTS_DIR, f"{symbol}_short_lr_weights.json")


def load_weights_short(symbol: str) -> dict | None:
    path = _weights_path_short(symbol)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        pkg = json.load(f)
    if pkg.get("feat_version", 1) != FEAT_VERSION:
        return None
    return pkg


def train_short(symbol: str, candles: list[dict], split: float = SPLIT,
                verbose: bool = True) -> dict:
    """Train a SHORT-direction logistic regression for symbol.

    Uses TOKEN_TRAIN_CONFIGS['{symbol}_SHORT'] (falls back to PYTH_SHORT defaults).
    Label y=1 when price FALLS tp_pct% before rising sl_pct% in HORIZON bars.
    Saves weights to {symbol}_short_lr_weights.json (separate from LONG weights).
    """
    cfg = TOKEN_TRAIN_CONFIGS.get(f"{symbol}_SHORT", {
        "label_mode":   "path_dependent_short",
        "tp_label_pct": 1.5,
        "sl_label_pct": 0.5,
        "horizon":      20,
    })
    label_mode   = cfg.get("label_mode",   "path_dependent_short")
    horizon      = cfg.get("horizon",      HORIZON)
    tp_label_pct = cfg.get("tp_label_pct", None)
    sl_label_pct = cfg.get("sl_label_pct", None)

    X_all = compute_features(candles)
    y_all = build_labels(candles, horizon=horizon, tp_label_pct=tp_label_pct,
                         sl_label_pct=sl_label_pct, label_mode=label_mode)

    idx   = np.where(y_all >= 0)[0]
    n_tr  = int(len(idx) * split)
    idx_tr = idx[:n_tr]
    idx_te = idx[n_tr:]

    X_tr, y_tr = X_all[idx_tr], y_all[idx_tr]
    X_te, y_te = X_all[idx_te], y_all[idx_te]

    mu  = X_tr.mean(axis=0)
    sig = X_tr.std(axis=0) + 1e-8
    X_tr_n = (X_tr - mu) / sig
    X_te_n = (X_te - mu) / sig

    w = _train(X_tr_n, y_tr)

    # Platt scaling on last 10% of train set
    cal_start = int(n_tr * 0.9)
    X_cal_n = (X_all[idx_tr[cal_start:]] - mu) / sig
    y_cal   = y_all[idx_tr[cal_start:]]
    raw_cal = _predict_proba(w, X_cal_n)
    logits_cal = np.log(raw_cal / (1 - raw_cal + 1e-10))
    platt_a, platt_b = _platt_scale(logits_cal, y_cal)

    # Evaluate on test set
    raw_te   = _predict_proba(w, X_te_n) if len(X_te_n) else np.array([])
    logit_te = np.log(raw_te / (1 - raw_te + 1e-10)) if len(raw_te) else np.array([])
    cal_te   = _sigmoid(platt_a * logit_te + platt_b) if len(logit_te) else np.array([])

    auc   = auc_roc(cal_te, y_te) if len(cal_te) else 0.5
    brier = brier_score(cal_te, y_te) if len(cal_te) else 0.25
    base = float(y_te.mean()) if len(y_te) else 0.0

    pkg = {
        "symbol":       f"{symbol}_short",
        "feat_version": FEAT_VERSION,
        "mu":           mu.tolist(),
        "sig":          sig.tolist(),
        "w":            w.tolist(),
        "platt_a":      float(platt_a),
        "platt_b":      float(platt_b),
        "metrics": {
            "auc":      float(auc),
            "brier":    float(brier),
            "base_wr":  base,
            "train_n":  int(len(idx_tr)),
            "test_n":   int(len(idx_te)),
        },
    }
    path = _weights_path_short(symbol)
    with open(path, "w") as f:
        json.dump(pkg, f)
    if verbose:
        print(f"  {symbol}_short: Brier={brier:.4f}  AUC={auc:.4f}  base_WR={base*100:.1f}%")
    return pkg


def predict_short(symbol: str, candles: list[dict]) -> float | None:
    """Return calibrated P(price falls) for the SHORT model on the latest bar.

    Returns None if short weights not trained or not enough history.
    """
    pkg = load_weights_short(symbol)
    if pkg is None:
        return None
    if len(candles) < WARM_UP:
        return None

    X_all = compute_features(candles)
    x = X_all[-1]

    mu  = np.array(pkg["mu"])
    sig = np.array(pkg["sig"])
    w   = np.array(pkg["w"])

    x_n   = (x - mu) / sig
    raw   = _sigmoid(np.dot(np.concatenate([[1.0], x_n]), w))
    logit = math.log(raw / (1 - raw + 1e-10))
    return float(_sigmoid(np.array([pkg["platt_a"] * logit + pkg["platt_b"]]))[0])


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Training logistic regression for all tokens...")
    results = train_all(verbose=True)
    print("\nSummary:")
    print(f"  {'Symbol':<8} {'Brier':>7} {'AUC':>7} {'Base WR':>9} {'Signal':>10}")
    print(f"  {'-'*45}")
    for r in results:
        m = r["metrics"]
        signal = "GOOD" if m["brier"] < 0.22 and m["auc"] > 0.58 else "WEAK"
        print(f"  {r['symbol']:<8} {m['brier']:>7.4f} {m['auc']:>7.4f} "
              f"{m['base_wr']*100:>8.1f}%  {signal}")
    print(f"\n  Brier < 0.22 = better than near-random")
    print(f"  AUC   > 0.58 = model ranks wins above losses")
    print(f"  Weights saved to: {WEIGHTS_DIR}")
