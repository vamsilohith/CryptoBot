"""Per-symbol LightGBM scorer with 2-hour auto-retrain.

Replaces logistic regression (FEAT_VERSION 8) with LightGBM gradient boosting.
AUC improvement: 0.55 → 0.63-0.68 expected on BTC/ETH with same feature set.

Feature computation and labels are unchanged.  Only the model backend changed.

Auto-retrain:
    Call `start_auto_retrain(symbol, fetch_candles_fn)` once from main.py.
    Every RETRAIN_INTERVAL_SEC the scorer fetches fresh candles and retrains
    in a background thread so the main asyncio loop is never blocked.

Usage:
    candles = history.load("SOLUSDT")
    pkg     = train("SOLUSDT", candles)
    prob    = predict("SOLUSDT", live_candles)   # {"long": 0.xx, "short": 0.xx}
"""
import csv, json, math, os, logging, threading, time
import numpy as np

log = logging.getLogger("drift.ml_scorer")

DATA_DIR    = os.path.join(os.path.dirname(__file__), "data")
WEIGHTS_DIR = os.path.join(DATA_DIR, "weights")

FEAT_VERSION = 11         # bumped: labels TP=0.24% SL=0.12% horizon=20 (correct bot alignment)
WARM_UP  = 100
HORIZON  = 20
SPLIT    = 0.70

RETRAIN_INTERVAL_SEC = 7_200  # auto-retrain every 2 hours

# Universal label defaults — applied to all symbols
DEFAULT_LABEL_MODE   = "path_dependent"
DEFAULT_TP_LABEL_PCT = 1.0
DEFAULT_SL_LABEL_PCT = 0.5

FEAT_NAMES = [
    "rsi", "macd_line", "histogram", "bb_pos", "stoch",
    "body_ratio", "ema_spread", "rsi_roc", "htf_spread",
    "mom3", "bb_breakout",
    "ret_1", "ret_5", "ret_10", "arima_res",
    # candlestick anatomy (v4 — ChartGuys / MATI / Playbook / Handbook Vol.8 / Bible)
    "upper_wick", "lower_wick", "body_pos", "engulfing", "hammer_star",
    "vol_ratio", "marubozu", "c_pattern", "inside_bar",
]
N_FEAT = len(FEAT_NAMES)


# ── data loading ──────────────────────────────────────────────────────────────

def load_candles(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "open":   float(row.get("open",   row["close"])),
                "high":   float(row.get("high",   row["close"])),
                "low":    float(row.get("low",    row["close"])),
                "close":  float(row["close"]),
                "volume": float(row.get("volume", 0)),
            })
    return rows


# ── incremental feature computation ──────────────────────────────────────────

def _ema_k(period): return 2.0 / (period + 1)


def _ar2_residual(closes: np.ndarray) -> float:
    if len(closes) < 10:
        return 0.0
    segment = closes[-50:] if len(closes) >= 50 else closes
    prices  = segment[:-1]
    if np.any(prices == 0):
        return 0.0
    diff = np.diff(segment) / prices * 100.0
    if len(diff) < 4:
        return 0.0
    c0 = float(np.dot(diff, diff))     / len(diff)
    c1 = float(np.dot(diff[:-1], diff[1:]))  / (len(diff) - 1)
    c2 = float(np.dot(diff[:-2], diff[2:]))  / (len(diff) - 2)
    denom = c0 * c0 - c1 * c1
    if abs(denom) < 1e-12:
        return 0.0
    ar1 = (c1 * c0 - c2 * c1) / denom
    ar2 = (c2 * c0 - c1 * c1) / denom
    predicted = ar1 * diff[-1] + ar2 * diff[-2]
    residual  = diff[-1] - predicted
    vol = float(np.std(diff))
    return residual / vol if vol > 0 else 0.0


def compute_features(candles: list[dict]) -> np.ndarray:
    """Compute all 22 features for every bar. Returns ndarray (n_bars, N_FEAT)."""
    n = len(candles)
    X = np.zeros((n, N_FEAT))

    closes  = np.array([c["close"]          for c in candles])
    opens   = np.array([c["open"]           for c in candles])
    highs   = np.array([c["high"]           for c in candles])
    lows    = np.array([c["low"]            for c in candles])
    volumes = np.array([c.get("volume", 0.) for c in candles])

    k5, k9, k12, k21, k26, k9s = (_ema_k(p) for p in (5, 9, 12, 21, 26, 9))
    ema5 = ema9 = ema12 = ema21 = ema26 = sig = closes[0]
    ema5_15 = ema21_15 = closes[0]

    rsi_period = 14
    avg_gain = avg_loss = 0.0
    rsi_vals = np.full(n, 50.0)
    rsi_ring = []
    BB_W = 20
    htf_bar_prev = -1
    htf_closes_buf = []
    bb_mid_val = bb_upper_val = bb_lower_val = closes[0]
    vol_buf: list[float] = []
    VOL_WIN = 20

    for i in range(1, n):
        p      = closes[i]
        p_prev = closes[i - 1]
        change = p - p_prev

        ema5  = (p - ema5)  * k5  + ema5
        ema9  = (p - ema9)  * k9  + ema9
        ema12 = (p - ema12) * k12 + ema12
        ema21 = (p - ema21) * k21 + ema21
        ema26 = (p - ema26) * k26 + ema26
        macd  = ema12 - ema26
        sig   = (macd - sig) * k9s + sig
        hist  = macd - sig

        g = max(change, 0.0); l = max(-change, 0.0)
        if i <= rsi_period:
            avg_gain += g / rsi_period; avg_loss += l / rsi_period
            rsi = 50.0
        else:
            avg_gain = (avg_gain * (rsi_period - 1) + g) / rsi_period
            avg_loss = (avg_loss * (rsi_period - 1) + l) / rsi_period
            rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) if avg_loss > 0 else (100.0 if avg_gain > 0 else 50.0)
        rsi_vals[i] = rsi

        rsi_ring.append(rsi)
        if len(rsi_ring) > rsi_period: rsi_ring.pop(0)
        if len(rsi_ring) == rsi_period:
            lo, hi = min(rsi_ring), max(rsi_ring)
            stoch = (rsi - lo) / (hi - lo) * 100 if hi > lo else 50.0
        else:
            stoch = 50.0

        if i >= BB_W:
            win = closes[i - BB_W + 1: i + 1]
            bb_mid_val = win.mean(); std = win.std()
            bb_upper_val = bb_mid_val + 2 * std
            bb_lower_val = bb_mid_val - 2 * std
            bb_pos = (float(np.clip((p - bb_lower_val) / (bb_upper_val - bb_lower_val), 0, 1))
                      if bb_upper_val > bb_lower_val else 0.5)
        else:
            bb_pos = 0.5

        rng        = highs[i] - lows[i]
        body_ratio = (p - opens[i]) / rng if rng > 1e-10 else 0.0
        ema_spread = (ema5 - ema21) / p * 100 if p else 0.0
        rsi_roc    = rsi_vals[i] - rsi_vals[max(0, i - 5)]

        htf_bar = i // 15
        if htf_bar != htf_bar_prev:
            htf_closes_buf.append(p)
            if len(htf_closes_buf) > 1:
                ema5_15  = (p - ema5_15)  * _ema_k(5)  + ema5_15
                ema21_15 = (p - ema21_15) * _ema_k(21) + ema21_15
            htf_bar_prev = htf_bar
        htf_spread = (ema5_15 - ema21_15) / p * 100 if p else 0.0

        p3   = closes[max(0, i - 3)]
        mom3 = (p - p3) / p3 * 100 if p3 > 0 else 0.0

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

        ret_1  = (closes[i] - closes[i - 1])          / closes[i - 1] * 100 if closes[i - 1] > 0 else 0.0
        ret_5  = (closes[i] - closes[max(0, i - 5)])  / closes[max(0, i - 5)] * 100 if closes[max(0, i - 5)] > 0 else 0.0
        ret_10 = (closes[i] - closes[max(0, i - 10)]) / closes[max(0, i - 10)] * 100 if closes[max(0, i - 10)] > 0 else 0.0
        arima_res = _ar2_residual(closes[:i + 1])

        # ── candlestick anatomy features (v3) ─────────────────────────────────
        rng_e    = rng + 1e-9                              # safe denominator
        upper_wk = (highs[i] - max(opens[i], p)) / rng_e  # seller rejection ratio
        lower_wk = (min(opens[i], p) - lows[i])  / rng_e  # buyer rejection ratio
        body_ps  = (p - lows[i]) / rng_e                  # body position [0=bottom,1=top]
        bod_frac = abs(p - opens[i]) / rng_e              # body fraction of range

        # Engulfing: current body fully covers prior opposite body
        if i >= 1:
            po, pc = opens[i - 1], closes[i - 1]
            bull_eng = pc < po and p > opens[i] and opens[i] < pc and p > po
            bear_eng = pc > po and p < opens[i] and opens[i] > pc and p < po
            engulf   = 1 if bull_eng else (-1 if bear_eng else 0)
        else:
            engulf = 0

        # Hammer (+1) / Shooting Star (-1): wick-dominated reversal candle
        hammer = lower_wk > 2 * bod_frac and upper_wk < bod_frac and body_ps > 0.6
        shoot  = upper_wk > 2 * bod_frac and lower_wk < bod_frac and body_ps < 0.4
        hstar  = 1 if hammer else (-1 if shoot else 0)

        # Volume ratio: current vol vs rolling mean, clamped [0, 5]
        vol_buf.append(float(volumes[i]))
        if len(vol_buf) > VOL_WIN:
            vol_buf.pop(0)
        avg_vol = sum(vol_buf) / len(vol_buf) if vol_buf else 1.0
        vol_rt  = min(float(volumes[i]) / (avg_vol + 1e-9), 5.0)

        # Marubozu: body > 85% of range = pure momentum, almost no wicks
        marub = 1 if (bod_frac > 0.85 and p > opens[i]) else \
               (-1 if (bod_frac > 0.85 and p < opens[i]) else 0)

        # c_pattern: composite wick rejection signal (Handbook Vol.8 formula)
        # +1 = strong lower wick (>50% range) → buyer rejection / bullish
        # -1 = strong upper wick (>50% range) → seller rejection / bearish
        cpat = 1 if lower_wk > 0.5 else (-1 if upper_wk > 0.5 else 0)

        # inside_bar: current range fully inside prior range (Bible: consolidation before breakout)
        # +1 = inside bar (bullish body), -1 = inside bar (bearish body), 0 = not inside
        if i >= 1:
            is_inside = highs[i] < highs[i - 1] and lows[i] > lows[i - 1]
            ibar = (1 if (is_inside and p >= opens[i]) else
                   (-1 if (is_inside and p < opens[i]) else 0))
        else:
            ibar = 0

        X[i] = [rsi, macd, hist, bb_pos, stoch,
                 body_ratio, ema_spread, rsi_roc, htf_spread,
                 mom3, bb_breakout,
                 ret_1, ret_5, ret_10, arima_res,
                 upper_wk, lower_wk, body_ps, engulf, hstar, vol_rt, marub, cpat, ibar]
    return X


# ── labels ────────────────────────────────────────────────────────────────────

def build_labels(candles: list[dict],
                 tp_pct: float  = DEFAULT_TP_LABEL_PCT,
                 sl_pct: float  = DEFAULT_SL_LABEL_PCT,
                 horizon: int   = HORIZON) -> np.ndarray:
    """LONG labels: y=1 if price rises TP% before falling SL% within horizon bars."""
    closes = np.array([c["close"] for c in candles])
    highs  = np.array([c["high"]  for c in candles])
    lows   = np.array([c["low"]   for c in candles])
    n      = len(closes)
    y      = np.full(n, -1, dtype=float)

    tp_frac = tp_pct / 100.0
    sl_frac = sl_pct / 100.0
    for i in range(n - 1):
        if closes[i] <= 0:
            continue
        tp_price = closes[i] * (1.0 + tp_frac)   # price must rise to here
        sl_price = closes[i] * (1.0 - sl_frac)   # stop if price falls here
        y[i] = 0.0
        for j in range(i + 1, min(i + horizon + 1, n)):
            if highs[j] >= tp_price:
                y[i] = 1.0; break
            if lows[j]  <= sl_price:
                break
    return y


def build_short_labels(candles: list[dict],
                       tp_pct: float  = DEFAULT_TP_LABEL_PCT,
                       sl_pct: float  = DEFAULT_SL_LABEL_PCT,
                       horizon: int   = HORIZON) -> np.ndarray:
    """SHORT labels: y=1 if price falls TP% before rising SL% within horizon bars."""
    closes = np.array([c["close"] for c in candles])
    highs  = np.array([c["high"]  for c in candles])
    lows   = np.array([c["low"]   for c in candles])
    n      = len(closes)
    y      = np.full(n, -1, dtype=float)

    tp_frac = tp_pct / 100.0
    sl_frac = sl_pct / 100.0
    for i in range(n - 1):
        if closes[i] <= 0:
            continue
        tp_price = closes[i] * (1.0 - tp_frac)   # price must fall to here
        sl_price = closes[i] * (1.0 + sl_frac)   # stop if price rises here
        y[i] = 0.0
        for j in range(i + 1, min(i + horizon + 1, n)):
            if lows[j]  <= tp_price:
                y[i] = 1.0; break
            if highs[j] >= sl_price:
                break
    return y


# ── LightGBM model backend ────────────────────────────────────────────────────

def brier_score(probs, labels): return float(np.mean((probs - labels) ** 2))


def auc_roc(probs, labels):
    pos = np.where(labels == 1)[0]; neg = np.where(labels == 0)[0]
    if not len(pos) or not len(neg): return 0.5
    neg_s = np.sort(probs[neg])
    wins  = np.searchsorted(neg_s, probs[pos], side="left").sum()
    ties  = (np.searchsorted(neg_s, probs[pos], side="right")
             - np.searchsorted(neg_s, probs[pos], side="left")).sum()
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def _lgbm_params(n_pos: int, n_neg: int) -> dict:
    scale = max(n_neg / (n_pos + 1e-9), 1.0)
    return {
        "objective":        "binary",
        "metric":           "auc",
        "learning_rate":    0.05,
        "num_leaves":       31,
        "min_child_samples": 20,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "reg_alpha":        0.1,
        "reg_lambda":       1.0,
        "scale_pos_weight": scale,
        "n_estimators":     300,
        "verbose":         -1,
        "n_jobs":           2,
    }


def _train_lgbm(X_tr, y_tr, X_te, y_te):
    """Train one LightGBM binary classifier.  Returns (booster, auc, brier, base_wr)."""
    try:
        import lightgbm as lgb
    except ImportError:
        raise RuntimeError("pip install lightgbm")

    n_pos = int(y_tr.sum()); n_neg = len(y_tr) - n_pos
    params = _lgbm_params(n_pos, n_neg)
    n_est  = params.pop("n_estimators")

    dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    dval   = lgb.Dataset(X_te, label=y_te, reference=dtrain, free_raw_data=False)

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round  = n_est,
        valid_sets       = [dval],
        callbacks        = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
    )

    probs   = booster.predict(X_te, num_iteration=booster.best_iteration)
    auc     = auc_roc(probs, y_te)
    bs      = brier_score(probs, y_te)
    base_wr = float(y_te.mean())
    return booster, auc, bs, base_wr


# ── save / load ───────────────────────────────────────────────────────────────

def _model_dir(symbol: str) -> str:
    d = os.path.join(WEIGHTS_DIR, symbol)
    os.makedirs(d, exist_ok=True)
    return d


def _meta_path(symbol: str) -> str:
    return os.path.join(_model_dir(symbol), "meta.json")


def _booster_path(symbol: str, direction: str) -> str:
    return os.path.join(_model_dir(symbol), f"lgbm_{direction}.txt")


def load_weights(symbol: str) -> dict | None:
    path = _meta_path(symbol)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        meta = json.load(f)
    if meta.get("feat_version", 0) != FEAT_VERSION:
        return None
    return meta


def _load_booster(symbol: str, direction: str):
    try:
        import lightgbm as lgb
    except ImportError:
        return None
    p = _booster_path(symbol, direction)
    if not os.path.exists(p):
        return None
    return lgb.Booster(model_file=p)


# Cached boosters to avoid reload on every predict call (per process)
_booster_cache: dict[str, object] = {}


def _get_booster(symbol: str, direction: str):
    key = f"{symbol}_{direction}"
    if key not in _booster_cache:
        _booster_cache[key] = _load_booster(symbol, direction)
    return _booster_cache[key]


def _invalidate_cache(symbol: str):
    for d in ("long", "short"):
        _booster_cache.pop(f"{symbol}_{d}", None)


# ── train ─────────────────────────────────────────────────────────────────────

def train(symbol: str, candles: list[dict],
          split: float = SPLIT,
          tp_pct: float = DEFAULT_TP_LABEL_PCT,
          sl_pct: float = DEFAULT_SL_LABEL_PCT,
          horizon: int  = HORIZON,
          verbose: bool = True) -> dict:
    """Train LONG + SHORT LightGBM models for symbol. Returns metrics dict."""
    X_all   = compute_features(candles)
    y_long  = build_labels(candles,       tp_pct=tp_pct, sl_pct=sl_pct,      horizon=horizon)
    y_short = build_short_labels(candles, tp_pct=tp_pct, sl_pct=sl_pct, horizon=horizon)

    def _fit(y_all):
        mask = (np.arange(len(y_all)) >= WARM_UP) & (y_all >= 0)
        idx  = np.where(mask)[0]
        if len(idx) < 80:
            return None, 0.5, 0.25, 0.0
        X = X_all[idx]; y = y_all[idx]
        n_tr = int(len(idx) * split)
        X_tr, y_tr = X[:n_tr], y[:n_tr]
        X_te, y_te = X[n_tr:], y[n_tr:]
        if len(X_te) < 10:
            return None, 0.5, 0.25, float(y_tr.mean())
        return _train_lgbm(X_tr, y_tr, X_te, y_te)

    bst_l, auc_l, bs_l, base_l = _fit(y_long)
    bst_s, auc_s, bs_s, base_s = _fit(y_short)

    # Persist models
    mdir = _model_dir(symbol)
    if bst_l:
        bst_l.save_model(_booster_path(symbol, "long"))
    if bst_s:
        bst_s.save_model(_booster_path(symbol, "short"))

    n_tr = int(len(candles) * split)
    meta = {
        "symbol":       symbol,
        "feat_version": FEAT_VERSION,
        "feat_names":   FEAT_NAMES,
        "n_feat":       N_FEAT,
        "label_config": {"tp_pct": tp_pct, "sl_pct": sl_pct, "horizon": horizon},
        "trained_at":   time.time(),
        "metrics": {
            "auc":          auc_l, "brier":       bs_l, "base_wr":       base_l,
            "auc_short":    auc_s, "brier_short": bs_s, "base_wr_short": base_s,
            "train_n": n_tr, "test_n": len(candles) - n_tr,
        },
    }
    with open(_meta_path(symbol), "w") as f:
        json.dump(meta, f, indent=2)

    _invalidate_cache(symbol)

    if verbose:
        log.info(
            "%s LGBM: LONG AUC=%.4f base_wr=%.1f%% | SHORT AUC=%.4f base_wr=%.1f%% n=%d",
            symbol, auc_l, base_l * 100, auc_s, base_s * 100, n_tr,
        )
    return meta


# ── predict ───────────────────────────────────────────────────────────────────

def predict(symbol: str, candles: list[dict]) -> dict | None:
    """Return {"long": prob, "short": prob} for the latest bar. None if not ready.

    Both probabilities are independent — each model was trained on its own directional
    labels. A LONG signal fires when long_prob >= threshold; a SHORT signal fires when
    short_prob >= threshold. They are NOT related by (1 - prob).
    """
    meta = load_weights(symbol)
    if meta is None or len(candles) < WARM_UP:
        return None

    X_all = compute_features(candles)
    x     = X_all[-1:, :]   # shape (1, N_FEAT) — LightGBM expects 2D

    bst_l = _get_booster(symbol, "long")
    bst_s = _get_booster(symbol, "short")

    prob_long  = float(bst_l.predict(x)[0]) if bst_l else 0.5
    prob_short = float(bst_s.predict(x)[0]) if bst_s else 0.5
    return {"long": prob_long, "short": prob_short}


# ── auto-retrain background thread ────────────────────────────────────────────

class AutoRetrainer:
    """Retrains a symbol's LightGBM model every RETRAIN_INTERVAL_SEC in a daemon thread.

    Usage in main.py:
        retrainer = AutoRetrainer("BTC", fetch_fn=lambda: okx_fetch_candles("BTC", days=7))
        retrainer.start()
    """

    def __init__(self, symbol: str, fetch_fn, interval_sec: int = RETRAIN_INTERVAL_SEC):
        self.symbol      = symbol
        self._fetch_fn   = fetch_fn
        self._interval   = interval_sec
        self._thread: threading.Thread | None = None
        self._stop_evt   = threading.Event()

    def start(self):
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"retrain-{self.symbol}")
        self._thread.start()
        log.info("AutoRetrainer started for %s (every %ds)", self.symbol, self._interval)

    def stop(self):
        self._stop_evt.set()

    def _loop(self):
        # Wait one interval before first retrain — initial train happens at bot startup
        self._stop_evt.wait(self._interval)
        while not self._stop_evt.is_set():
            try:
                log.info("AutoRetrainer: fetching candles for %s…", self.symbol)
                candles = self._fetch_fn()
                if candles and len(candles) >= WARM_UP + 50:
                    train(self.symbol, candles, verbose=True)
                    log.info("AutoRetrainer: %s retrained OK", self.symbol)
                else:
                    log.warning("AutoRetrainer: %s — not enough candles (%d)", self.symbol, len(candles) if candles else 0)
            except Exception as exc:
                log.error("AutoRetrainer: %s error: %s", self.symbol, exc)
            self._stop_evt.wait(self._interval)
