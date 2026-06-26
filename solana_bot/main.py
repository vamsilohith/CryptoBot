"""Solana mid-cap momentum bot — main entry point.

    python main.py                 # live mode (SOLANA_PAPER=false)
    python main.py --simulate      # offline paper mode using SimulatedFeed
    python main.py --live          # alias for live mode

Two-speed loop:
  • Fast loop  (every 2 s, background thread): _manage_positions()
      Checks SL / trail / TP on the current Jupiter tick price.
      Uses current_bar_high_for() — the rolling max price in the live 60-s
      window — so intrabar spikes arm the trailing stop even between bar closes.
  • Slow loop  (every 30 s, main thread): _scan() + _print_snapshot()
      ML signal generation needs stable 1-min bars; no need to run faster.
"""

import argparse
import csv as _csv
import logging
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))

import config
import dashboard_server
import executor
import executor_drift
import fetch_history
import ml_scorer
import scorer as sc
import strategy as st
from indicators import calc_atr, calc_ema
from pairs import make_pairs
from price_feed import JupiterFeed, SimulatedFeed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("solana.main")

WARM_UP_BARS   = 100   # match ml_scorer.WARM_UP — bars needed before features stabilise

# Per-token P(win) thresholds (from walk-forward backtest sweep)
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

# Per-token TP/SL/hold overrides — tokens listed here bypass regime detection
TOKEN_TRADE_PARAMS = {
    "WBTC": {
        "tp_pct":   0.8,
        "sl_pct":   0.3,
        "max_hold": 60,
    },
    "PYTH": {
        "tp_pct":   1.5,
        "sl_pct":   0.5,
        "max_hold": 15,
    },
}

# Per-token SHORT signal thresholds — fire when ML prob < this (deep downtrend)
SHORT_THRESHOLD_DEFAULT = 0.20
TOKEN_SHORT_THRESHOLDS: dict[str, float] = {
    "PYTH":   0.20,
    "JTO":    0.20,
    "WIF":    0.20,
    "BONK":   0.20,
    "JUP":    0.20,
    "DRIFT":  0.20,
    "KMNO":   0.20,
    "POPCAT": 0.20,
    "RAY":    0.20,
    "WBTC":   0.20,
}

# Suppress repeated "regime=ranging" log lines per token (max once per 5 min)
_REGIME_LOG_SUPPRESS: dict = {}


def _ml_signal(symbol: str, candles: list) -> dict | None:
    """Run ML scorer + regime detection. Returns signal dict or None."""
    threshold = TOKEN_THRESHOLDS.get(symbol, DEFAULT_THRESHOLD)
    prob = ml_scorer.predict(symbol, candles)
    log.info("%-6s | prob=%.4f  threshold=%.2f  %s",
             symbol, prob if prob is not None else 0.0, threshold,
             ">>> SIGNAL" if (prob is not None and prob >= threshold) else "below threshold")
    if prob is None or prob < threshold:
        return None

    prices = [c["close"] for c in candles]
    last   = prices[-1]
    if not last:
        return None

    atr            = calc_atr(prices)
    ema5           = calc_ema(prices, 5)
    ema21          = calc_ema(prices, 21)
    atr_pct        = atr / last * 100.0
    ema_spread_pct = abs(ema5 - ema21) / last * 100.0

    # Tokens with custom params bypass regime detection entirely
    tparams = TOKEN_TRADE_PARAMS.get(symbol)
    if tparams:
        return {
            "action":  "BUY",
            "prob":    prob,
            "score":   int(prob * 100),
            "regime":  "trending",
            "tp_pct":  tparams["tp_pct"],
            "sl_pct":  tparams["sl_pct"],
            "atr_pct": atr_pct,
        }

    regime = sc.detect_regime(atr_pct, ema_spread_pct)
    if regime == "ranging":
        # Log once per 5 min so the user can diagnose silent tokens
        now = time.time()
        if now >= _REGIME_LOG_SUPPRESS.get(symbol, 0):
            log.info("%-6s | prob=%.3f passes threshold but regime=ranging "
                     "(atr=%.3f%% ema_spr=%.3f%%) — skipping",
                     symbol, prob, atr_pct, ema_spread_pct)
            _REGIME_LOG_SUPPRESS[symbol] = now + 300
        return None

    tp_pct, sl_pct = sc.targets_for_regime(regime, atr_pct)

    return {
        "action":   "BUY",
        "prob":     prob,
        "score":    int(prob * 100),
        "regime":   regime,
        "tp_pct":   tp_pct,
        "sl_pct":   sl_pct,
        "atr_pct":  atr_pct,
    }


def _short_signal(symbol: str, candles: list) -> dict | None:
    """Return a SHORT signal dict when token is in confirmed downtrend.

    Fires when ML prob < SHORT_THRESHOLD (model strongly rejects uptrend)
    AND ema5 is below ema21 by at least 0.15% (short-term downtrend confirmed).
    """
    prob = ml_scorer.predict(symbol, candles)
    if prob is None:
        return None
    thr = TOKEN_SHORT_THRESHOLDS.get(symbol, SHORT_THRESHOLD_DEFAULT)
    if prob >= thr:
        return None

    prices = [c["close"] for c in candles]
    last   = prices[-1]
    if not last:
        return None

    ema5           = calc_ema(prices, 5)
    ema21          = calc_ema(prices, 21)
    ema_spread_pct = (ema5 - ema21) / last * 100.0   # negative in downtrend

    if ema_spread_pct >= -0.15:
        return None   # not a confirmed downtrend

    tparams = TOKEN_TRADE_PARAMS.get(symbol, {})
    tp_pct  = tparams.get("tp_pct", 1.5)
    sl_pct  = tparams.get("sl_pct", 0.5)

    log.info("%-6s | prob=%.4f  SHORT SIGNAL (ema_spread=%.3f%%)",
             symbol, prob, ema_spread_pct)
    return {
        "action":          "SHORT",
        "prob":            prob,
        "score":           int((1.0 - prob) * 100),
        "tp_pct":          tp_pct,
        "sl_pct":          sl_pct,
        "ema_spread_pct":  ema_spread_pct,
    }


POSITION_LOOP_INTERVAL = 2   # seconds between fast position-management ticks


class SolanaBot:
    def __init__(self, feed=None, pairs=None):
        self._pairs          = pairs or []
        self._feed           = feed
        self._positions: dict = {}        # symbol → position dict
        self._cooldown_until: dict = {}   # symbol → unix timestamp
        self._pos_lock       = threading.Lock()
        self._start_time     = time.time()
        self._start_balance  = executor.get_usdc_balance()
        self._paused         = False
        self._stop_requested = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        log.info("Solana bot starting | PAPER=%s | capital=%.2f USDC | pairs=%s",
                 config.PAPER, self._start_balance, [p.symbol for p in self._pairs])
        config.validate()

        dashboard_server.start(port=8080, paper=config.PAPER)
        logging.getLogger().addHandler(dashboard_server.log_handler())

        self._feed.start()
        # Smart wait: poll every 5 s until at least one token has WARM_UP_BARS bars
        # (JupiterFeed bootstraps JTO in ~5 s, so this exits very quickly in practice)
        log.info("Waiting for bar bootstrap to complete …")
        deadline = time.time() + 600  # 10-minute hard timeout
        while time.time() < deadline:
            ready = sum(1 for p in self._pairs
                        if self._feed.bar_count(p.symbol) >= WARM_UP_BARS)
            if ready > 0:
                log.info("%d token(s) ready — starting scan loop", ready)
                break
            time.sleep(5)

        # Fast position-management thread — checks SL/TP/trail every 2 seconds
        # using live Jupiter tick prices so intrabar moves are not missed.
        pos_thread = threading.Thread(
            target=self._position_loop, daemon=True, name="pos-loop"
        )
        pos_thread.start()

        while True:
            try:
                # Check dashboard control commands
                ctrl = dashboard_server.get_bot_control()
                if ctrl == "pause":
                    self._paused = True
                    dashboard_server.set_bot_status("paused")
                    log.info("Bot PAUSED — existing positions still managed")
                elif ctrl == "start":
                    self._paused = False
                    dashboard_server.set_bot_status("running")
                    log.info("Bot RESUMED")
                elif ctrl == "stop":
                    self._stop_requested = True
                    dashboard_server.set_bot_status("stopped")
                    log.info("Bot STOP requested")
                    break
                elif ctrl == "restart":
                    log.info("Bot RESTART requested — re-execing process …")
                    self._feed.stop()
                    import os as _os
                    _os.execv(sys.executable, [sys.executable] + sys.argv)

                if not self._paused:
                    self._scan()
                self._print_snapshot()
            except KeyboardInterrupt:
                log.info("Shutting down …")
                break
            except Exception as exc:
                log.error("Scan error: %s", exc, exc_info=True)
            fired = self._feed.wait_for_bar(timeout=65)
            if not fired:
                log.warning("SCAN | No bar closed in 65s — feed may be stalled")

        self._feed.stop()

    # ------------------------------------------------------------------
    # Fast position loop (background thread, every 2 s)
    # ------------------------------------------------------------------

    def _position_loop(self):
        """Run _manage_positions every POSITION_LOOP_INTERVAL seconds."""
        while True:
            try:
                self._manage_positions()
            except Exception as exc:
                log.error("Position loop error: %s", exc, exc_info=True)
            time.sleep(POSITION_LOOP_INTERVAL)

    # ------------------------------------------------------------------
    # Scan for new entries
    # ------------------------------------------------------------------

    def _scan(self):
        with self._pos_lock:
            n_open    = len(self._positions)
            open_keys = set(self._positions)
        if n_open >= config.MAX_CONCURRENT:
            return

        long_candidates  = []
        short_candidates = []

        for pair in self._pairs:
            sym = pair.symbol
            if time.time() < self._cooldown_until.get(sym, 0):
                continue

            candles = self._feed.candles_for(sym)
            if len(candles) < WARM_UP_BARS:
                continue

            long_key  = sym
            short_key = f"{sym}:SHORT"

            # LONG signal — only when neither a long nor a short is open for this symbol
            if long_key not in open_keys and short_key not in open_keys:
                result = _ml_signal(sym, candles)
                if result:
                    long_candidates.append((pair, result))

            # SHORT signal — only when no position open for this symbol
            if short_key not in open_keys and long_key not in open_keys:
                short_result = _short_signal(sym, candles)
                if short_result:
                    short_candidates.append((pair, short_result))

        # Rank: longs by ML prob (ascending confidence), shorts by score (descending)
        long_candidates.sort(key=lambda x: x[1]["prob"], reverse=True)
        short_candidates.sort(key=lambda x: x[1]["score"], reverse=True)

        slots = config.MAX_CONCURRENT - n_open
        filled = 0

        for pair, result in long_candidates:
            if filled >= slots:
                break
            sym = pair.symbol
            with self._pos_lock:
                already = sym in self._positions or f"{sym}:SHORT" in self._positions
            if not already:
                self._open_position(pair, result)
                filled += 1

        for pair, result in short_candidates:
            if filled >= slots:
                break
            sym = pair.symbol
            with self._pos_lock:
                already = f"{sym}:SHORT" in self._positions or sym in self._positions
            if not already:
                self._open_short_position(pair, result)
                filled += 1

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _manage_positions(self):
        with self._pos_lock:
            positions_snapshot = dict(self._positions)

        # Handle dashboard position actions (stay = extend time, close = force exit)
        pending_actions = dashboard_server.pop_position_actions()
        for key, action in pending_actions.items():
            if key not in positions_snapshot:
                continue
            pos = positions_snapshot[key]
            if action == "stay":
                max_hold = TOKEN_TRADE_PARAMS.get(pos.get("symbol", key), {}).get(
                    "max_hold", config.MAX_HOLD_MINUTES)
                pos["open_time"] = pos["open_time"] + max_hold * 60
                log.info("STAY  %s | time-stop extended by %d min", key, max_hold)
            elif action == "close":
                log.info("FORCE CLOSE %s | dashboard request", key)
                if pos.get("direction") == "short":
                    self._close_short_position(key, pos, "MANUAL")
                else:
                    self._close_position(key, pos, "MANUAL")
                positions_snapshot.pop(key, None)

        to_close = []
        for key, pos in positions_snapshot.items():
            sym   = pos.get("symbol", key)   # shorts store symbol; longs use key=symbol
            price = self._feed.last_price_for(sym)
            if price <= 0:
                continue

            if pos.get("direction") == "short":
                # SHORT position — track intrabar low for trailing stop
                intrabar_low = self._feed.current_bar_low_for(sym)
                if intrabar_low > 0:
                    st.update_low_water(pos, intrabar_low)

                held_mins = (time.time() - pos["open_time"]) / 60
                max_hold  = TOKEN_TRADE_PARAMS.get(sym, {}).get("max_hold", config.MAX_HOLD_MINUTES)
                if held_mins >= max_hold:
                    to_close.append((key, pos, "TIME"))
                    continue

                reason = st.price_exit_reason_short(pos, price, intrabar_low or price)
                if reason:
                    to_close.append((key, pos, reason))
            else:
                # LONG position — track intrabar high for trailing stop
                intrabar_high = self._feed.current_bar_high_for(sym)
                if intrabar_high > 0:
                    st.update_high_water(pos, intrabar_high)

                held_mins = (time.time() - pos["open_time"]) / 60
                max_hold  = TOKEN_TRADE_PARAMS.get(sym, {}).get("max_hold", config.MAX_HOLD_MINUTES)
                if held_mins >= max_hold:
                    to_close.append((key, pos, "TIME"))
                    continue

                reason = st.price_exit_reason(pos, price)
                if reason:
                    to_close.append((key, pos, reason))

        for key, pos, reason in to_close:
            if pos.get("direction") == "short":
                self._close_short_position(key, pos, reason)
            else:
                self._close_position(key, pos, reason)

    # ------------------------------------------------------------------
    # Open / close helpers
    # ------------------------------------------------------------------

    def _open_position(self, pair, signal):
        balance = executor.get_usdc_balance()
        if config.COMPOUND_PCT > 0:
            # Compound mode: size scales with balance; floor at MIN_TRADE_USDC
            raw  = balance * config.COMPOUND_PCT / 100
            size = max(raw, config.MIN_TRADE_USDC)
            size = min(size, balance * 0.95)
        else:
            size = min(config.TRADE_SIZE_USDC, balance * 0.95)
        if size < 1.0:
            log.warning("Balance too low to open %s (%.2f USDC)", pair.symbol, balance)
            return

        fill = executor.open_trade(pair, size, self._feed)
        if not fill:
            return

        tp_price = fill["fill_price"] * (1 + signal["tp_pct"] / 100)
        sl_price = fill["fill_price"] * (1 - signal["sl_pct"] / 100)

        pos = {
            "pair":         pair,
            "entry_price":  fill["fill_price"],
            "base_size":    fill["token_amount"],
            "usdc_spent":   fill["usdc_spent"],
            "tp_price":     tp_price,
            "sl_price":     sl_price,
            "tp_pct":       signal["tp_pct"],
            "sl_pct":       signal["sl_pct"],
            "regime":       signal["regime"],
            "score":        signal["score"],
            "open_time":    time.time(),
            "high_water":   fill["fill_price"],
            "trail_active": False,
        }
        st.init_trailing(pos)
        with self._pos_lock:
            self._positions[pair.symbol] = pos
        dashboard_server.record_open(pair.symbol, fill, signal)

        log.info(
            "OPEN  %-6s | entry=%.6f  TP=%.6f (+%.1f%%)  SL=%.6f (-%.1f%%)  "
            "prob=%.2f  regime=%s",
            pair.symbol, fill["fill_price"], tp_price, signal["tp_pct"],
            sl_price, signal["sl_pct"], signal["prob"], signal["regime"],
        )

    def _close_position(self, symbol: str, pos: dict, reason: str):
        fill = executor.close_trade(pos["pair"], pos["base_size"], self._feed)
        if not fill:
            return

        pnl_usdc = fill["usdc_received"] - pos["usdc_spent"]
        pnl_pct  = pnl_usdc / pos["usdc_spent"] * 100

        log.info(
            "CLOSE %-6s [%s] | exit=%.6f  PnL=%+.4f USDC (%+.2f%%)",
            symbol, reason, fill["fill_price"], pnl_usdc, pnl_pct,
        )

        if reason == "SL":
            self._cooldown_until[symbol] = time.time() + config.COOLDOWN_SECONDS

        dashboard_server.record_close(symbol, fill, pos, reason)
        with self._pos_lock:
            self._positions.pop(symbol, None)

    # ------------------------------------------------------------------
    # SHORT position helpers (Drift perpetuals)
    # ------------------------------------------------------------------

    def _open_short_position(self, pair, signal):
        symbol = pair.symbol
        balance = executor_drift.get_paper_balance() if config.DRIFT_PAPER else executor.get_usdc_balance()
        if config.COMPOUND_PCT > 0:
            raw  = balance * config.COMPOUND_PCT / 100
            size = max(raw, config.MIN_TRADE_USDC)
            size = min(size, balance * 0.95)
        else:
            size = min(config.TRADE_SIZE_USDC, balance * 0.95)
        if size < 1.0:
            log.warning("Drift balance too low to short %s (%.2f USDC)", symbol, balance)
            return

        price = self._feed.last_price_for(symbol)
        if price <= 0:
            return

        fill = executor_drift.open_short(symbol, size, price)
        if not fill:
            return

        tp_price = fill["fill_price"] * (1 - signal["tp_pct"] / 100)   # TP is BELOW entry
        sl_price = fill["fill_price"] * (1 + signal["sl_pct"] / 100)   # SL is ABOVE entry

        key = f"{symbol}:SHORT"
        pos = {
            "pair":        pair,
            "symbol":      symbol,
            "direction":   "short",
            "entry_price": fill["fill_price"],
            "usdc_size":   fill["usdc_size"],
            "tp_price":    tp_price,
            "sl_price":    sl_price,
            "tp_pct":      signal["tp_pct"],
            "sl_pct":      signal["sl_pct"],
            "score":       signal["score"],
            "open_time":   time.time(),
            "low_water":   fill["fill_price"],
            "trail_active": False,
        }
        with self._pos_lock:
            self._positions[key] = pos

        dashboard_server.record_open_short(symbol, fill, signal)
        log.info(
            "SHORT %-6s | entry=%.6f  TP=%.6f (-%.1f%%)  SL=%.6f (+%.1f%%)  "
            "prob=%.4f  drift_paper=%s",
            symbol, fill["fill_price"], tp_price, signal["tp_pct"],
            sl_price, signal["sl_pct"], signal["prob"], config.DRIFT_PAPER,
        )

    def _close_short_position(self, key: str, pos: dict, reason: str):
        symbol = pos["symbol"]
        price  = self._feed.last_price_for(symbol)
        if price <= 0:
            return

        fill = executor_drift.close_short(symbol, pos, price)
        if not fill:
            return

        pnl_usdc = fill["pnl_usdc"]
        pnl_pct  = pnl_usdc / pos["usdc_size"] * 100 if pos["usdc_size"] else 0.0

        log.info(
            "CLOSE %-6s [%s SHORT] | exit=%.6f  PnL=%+.4f USDC (%+.2f%%)",
            symbol, reason, fill["fill_price"], pnl_usdc, pnl_pct,
        )

        if reason == "SL":
            self._cooldown_until[symbol] = time.time() + config.COOLDOWN_SECONDS

        dashboard_server.record_close_short(symbol, fill, pos, reason)
        with self._pos_lock:
            self._positions.pop(key, None)

    # ------------------------------------------------------------------
    # Status snapshot
    # ------------------------------------------------------------------

    def _print_snapshot(self):
        balance = executor.get_usdc_balance()
        drift_bal = executor_drift.get_paper_balance() if config.DRIFT_PAPER else 0.0
        elapsed = (time.time() - self._start_time) / 3600
        pnl     = balance - self._start_balance
        open_symbols = list(self._positions.keys()) or ["—"]

        # Show warm-up progress so user knows feed is healthy but not yet ready
        live_interval = getattr(self._feed, "LIVE_INTERVAL", 60)
        for pair in self._pairs:
            bars = self._feed.bar_count(pair.symbol)
            if bars < WARM_UP_BARS:
                log.info("WARM-UP | %s: %d/%d bars accumulated (~%.0f min remaining)",
                         pair.symbol, bars, WARM_UP_BARS,
                         (WARM_UP_BARS - bars) * live_interval / 60)

        n_shorts = sum(1 for k in self._positions if k.endswith(":SHORT"))
        drift_info = f"  drift_bal={drift_bal:.2f}" if config.DRIFT_PAPER and n_shorts else ""
        log.info(
            "SNAP | balance=%.2f USDC | session P&L=%+.2f | open=%s | elapsed=%.1fh%s",
            balance, pnl, ",".join(open_symbols), elapsed, drift_info,
        )
        dashboard_server.update_state(balance, self._positions, self._feed,
                                      self._start_balance, self._start_time,
                                      drift_balance=drift_bal)


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------

_RETRAIN_DAYS = {
    "WBTC": 21,   # 60-bar horizon needs more training history for good AUC
    "PYTH": 21,   # 21-day sweep confirmed optimal; use same window at startup
}
_RETRAIN_DAYS_DEFAULT = 3


def _retrain_on_startup(pairs, days: int = _RETRAIN_DAYS_DEFAULT):
    """Fetch fresh 1-min data + retrain ML weights before entering the scan loop.

    Runs only in live/paper mode (not --simulate), so the model always reflects
    the same-day price patterns rather than weights trained days ago.
    Uses per-token day counts from _RETRAIN_DAYS when available.
    """
    fetched_any = False
    for pair in pairs:
        if not pair.pool_address:
            log.info("RETRAIN | %s has no pool_address — skipping fetch", pair.symbol)
            continue
        try:
            token_days = _RETRAIN_DAYS.get(pair.symbol, days)
            log.info("RETRAIN | Fetching %dd of %s history …", token_days, pair.symbol)
            candles = fetch_history.fetch_symbol(pair.symbol, pair.pool_address, token_days)
            if candles:
                # Use max of first/last timestamp — GeckoTerminal returns newest-first,
                # so candles[0] is newest. Taking max is safe regardless of ordering.
                newest_ts = max(int(candles[0][0]), int(candles[-1][0]))
                age_hours = (time.time() - newest_ts) / 3600
                if age_hours > 6:
                    log.warning("RETRAIN | %s: fetched data is %.1fh old — pool may be stale, "
                                "skipping save to protect existing CSV", pair.symbol, age_hours)
                else:
                    fetch_history.save_csv(pair.symbol, candles)
                    fetched_any = True
                    log.info("RETRAIN | %s: %.1fh old — fresh, saved", pair.symbol, age_hours)
            else:
                log.warning("RETRAIN | No candles returned for %s — using existing CSV", pair.symbol)
        except Exception as exc:
            log.warning("RETRAIN | Fetch failed for %s (%s) — using existing CSV", pair.symbol, exc)

    if fetched_any:
        log.info("RETRAIN | Training ML model on fresh data …")
        try:
            results = ml_scorer.train_all(verbose=False)
            for r in results:
                m = r.get("metrics", {})
                log.info("RETRAIN | %-6s  base_WR=%.1f%%  AUC=%.3f  test_n=%d",
                         r["symbol"], m.get("base_wr", 0) * 100,
                         m.get("auc", 0), m.get("test_n", 0))
        except Exception as exc:
            log.error("RETRAIN | Training failed (%s) — using existing weights", exc)
    else:
        log.warning("RETRAIN | No fresh data fetched — existing weights unchanged")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _build_simulated_feed(pairs):
    """Build a SimulatedFeed from cached CSV files for --simulate mode."""
    prices_by_sym  = {}
    candles_by_sym = {}
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    for pair in pairs:
        path = os.path.join(data_dir, f"{pair.symbol}_1m.csv")
        if os.path.exists(path):
            closes, candles = [], []
            with open(path, newline="") as f:
                for row in _csv.DictReader(f):
                    c = float(row["close"])
                    closes.append(c)
                    candles.append({
                        "open":   float(row.get("open",   c)),
                        "high":   float(row.get("high",   c)),
                        "low":    float(row.get("low",    c)),
                        "close":  c,
                        "volume": float(row.get("volume", 0)),
                    })
            prices_by_sym[pair.symbol]  = closes[-WARM_UP_BARS:]
            candles_by_sym[pair.symbol] = candles[-WARM_UP_BARS:]
            log.info("Loaded %d bars for %s from cache", len(closes), pair.symbol)
    return SimulatedFeed(prices_by_sym, candles_by_sym)


def main():
    parser = argparse.ArgumentParser(description="Solana mid-cap momentum bot")
    parser.add_argument("--live",     action="store_true", help="Enable live trading")
    parser.add_argument("--simulate", action="store_true", help="Use cached CSV data (offline)")
    args = parser.parse_args()

    if args.live:
        os.environ["SOLANA_PAPER"] = "false"
        config.reload()

    log.info("Mode: %s", "LIVE" if not config.PAPER else "PAPER")

    # Resolve pair configs — always use hardcoded fallback pools to avoid
    # GeckoTerminal pool-lookup 429s at startup
    pairs = make_pairs(config.PAIRS)

    if not pairs:
        log.error("No valid pairs found. Check SOLANA_PAIRS in .env.")
        sys.exit(1)

    # Refresh data + retrain ML before starting (live/paper modes only)
    if not args.simulate:
        _retrain_on_startup(pairs)

    # Build feed
    if args.simulate:
        feed = _build_simulated_feed(pairs)
    else:
        feed = JupiterFeed(pairs)  # bootstrap GT history then live Jupiter ticks

    bot = SolanaBot(feed=feed, pairs=pairs)
    bot.run()


if __name__ == "__main__":
    main()
