"""NEXUS SCALPER — multi-pair Coinbase Advanced Trade scalping bot.

Usage:
    python main.py              # live/sandbox/paper per .env settings
    python main.py --simulate   # offline random-walk feed (no network/keys)

The bot scans every configured pair each second, scores them with six
indicators, ranks the qualifying setups, and opens fee-adjusted limit trades
on the best ones up to MAX_CONCURRENT positions. Each position exits at its
take-profit / stop-loss (an exchange-side bracket in live mode) or at a
time-stop once it is comfortably in profit, freeing capital for the next
setup. The session stops when PROFIT_TARGET is reached or SESSION_HOURS pass.
"""

import argparse
import logging
import sys
import threading
import time
from collections import deque

from colorama import Fore, Style, init as colorama_init

import config
import executor
import scorer
import strategy
from websocket_feed import CoinbaseFeed, SimulatedFeed

MIN_HISTORY = 30
STATUS_INTERVAL_SECONDS = 1.0
MIN_TRADE_USD = 5.0

log = logging.getLogger("nexus.main")


class NexusBot:
    def __init__(self, simulate=False, headless=False):
        self.simulate = simulate
        self.headless = headless
        self.pairs = list(config.PAIRS)
        self.total_profit = 0.0
        self.wins = 0
        self.losses = 0
        self.positions = {}            # pair -> position dict
        self.last_scores = {}          # pair -> scorer result
        self._cooldown_until = {}      # pair -> timestamp it may be re-entered
        self.session_start = time.time()
        self.stop_reason = None
        self.events = deque(maxlen=100)
        self._balance = None
        self._balance_ts = 0.0
        self._stop_event = threading.Event()
        self._pos_lock = threading.RLock()

        feed_cls = SimulatedFeed if simulate else CoinbaseFeed
        self.feed = feed_cls(self.pairs, self.on_price)

    # -- helpers -------------------------------------------------------------

    def mode(self):
        if self.simulate:
            return "SIMULATE"
        if config.PAPER:
            return "PAPER"
        return "SANDBOX" if config.SANDBOX else "LIVE"

    def _max_hold_seconds(self):
        return config.MAX_HOLD_MINUTES * 60 if config.MAX_HOLD_MINUTES > 0 else None

    def _net_pnl(self, pos, price):
        """Estimated net PnL (after round-trip fees) if closed now at `price`."""
        return strategy.net_pnl(pos["entry_price"], pos["base_size"], price)

    def _trailing_hit(self, pos, price):
        return strategy.trailing_hit(pos, price)

    def _price_exit_reason(self, pos, price):
        """Exit decision (TP ceiling, trailing stop, SL) — shared with backtest."""
        return strategy.price_exit_reason(pos, price)

    def _log_event(self, text, color=None):
        self.events.appendleft({"time": time.time(), "text": text})
        if not self.headless:
            if color:
                print(f"\n{color}>>> {text}{Style.RESET_ALL}")
            else:
                print(f"\n>>> {text}")

    def _refresh_balance(self, force=False):
        now = time.time()
        if force or self._balance is None or now - self._balance_ts > 15:
            self._balance = executor.get_usdc_balance()
            self._balance_ts = now
        return self._balance

    # -- price tick handling -------------------------------------------------

    def on_price(self, pair, price):
        """Paper-mode fast TP/SL/trailing on every tick. Live is bracket-managed."""
        if not config.PAPER:
            return
        with self._pos_lock:
            pos = self.positions.get(pair)
            if pos is None:
                return
            reason = self._price_exit_reason(pos, price)
            if reason:
                self._close(pair, price, reason)

    # -- exits ---------------------------------------------------------------

    def _close(self, pair, price, reason):
        """Force-close one position (caller holds the lock)."""
        pos = self.positions.pop(pair, None)
        if pos is None:
            return
        bracket = pos.get("bracket_order_id")
        order_ids = [pos["order_id"]] + ([bracket] if bracket else [])
        pnl = executor.close_trade(
            pair, pos["base_size"], price, reason,
            entry_price=pos["entry_price"], open_order_ids=order_ids,
            quote_increment=pos.get("quote_increment"),
        )
        if pnl is None:
            log.error("Close failed for %s; position cleared without PnL", pair)
            return
        self._apply_pnl(pnl, pair, price, reason, verb="hit")

    def _apply_pnl(self, pnl, pair, price, reason, verb):
        """Record a realized PnL (caller holds the lock)."""
        self.total_profit += pnl
        if pnl >= 0:
            self.wins += 1
        else:
            self.losses += 1
        # Cool the pair down so we don't immediately re-enter the same move
        self._cooldown_until[pair] = time.time() + config.COOLDOWN_SECONDS
        color = Fore.GREEN if pnl >= 0 else Fore.RED
        self._log_event(
            f"{pair} {reason} {verb} @ ${price:,.4f} | PnL {pnl:+.2f} | "
            f"Session {self.total_profit:+.2f}",
            color,
        )
        if self.total_profit >= config.PROFIT_TARGET:
            self.request_stop("PROFIT TARGET reached")

    def manage_positions(self):
        """Check every open position for TP/SL (live: bracket) and time-stop."""
        max_hold = self._max_hold_seconds()
        for pair in list(self.positions):
            pos = self.positions.get(pair)
            if pos is None:
                continue
            price = self.feed.last_price_for(pair)

            if config.PAPER:
                if price is None:
                    continue
                with self._pos_lock:
                    pos = self.positions.get(pair)
                    if pos is None:
                        continue
                    reason = self._price_exit_reason(pos, price)
                    if reason:
                        self._close(pair, price, reason)
                    else:
                        held = time.time() - pos["opened_at"]
                        if max_hold and held >= max_hold and self._net_pnl(pos, price) > 0:
                            self._close(pair, price, "TIME")
                continue

            # Live: the exchange bracket owns the hard TP/SL — poll whether it
            # fired. The bot still manages the trailing stop and time-stop.
            result = executor.poll_close(pos)
            if result:
                with self._pos_lock:
                    if pair not in self.positions:
                        continue
                    if result["reason"] == "UNPROTECTED":
                        self._close(pair, price or pos["entry_price"], "UNPROTECTED")
                    else:
                        self.positions.pop(pair, None)
                        self._apply_pnl(result["pnl"], pair, result["exit_price"],
                                        result["reason"], verb="filled")
            elif price is not None:
                with self._pos_lock:
                    pos = self.positions.get(pair)
                    if pos is None:
                        continue
                    if self._trailing_hit(pos, price):
                        self._close(pair, price, "TRAIL")
                    else:
                        held = time.time() - pos["opened_at"]
                        if max_hold and held >= max_hold and self._net_pnl(pos, price) > 0:
                            self._close(pair, price, "TIME")

    # -- entries -------------------------------------------------------------

    def scan(self):
        """Score every pair that has enough history; store the results."""
        for pair in self.pairs:
            prices = list(self.feed.prices_for(pair))
            if len(prices) >= MIN_HISTORY:
                self.last_scores[pair] = scorer.score(prices)

    def open_new_trades(self):
        """Open the best qualifying setups up to MAX_CONCURRENT positions."""
        with self._pos_lock:
            free = config.MAX_CONCURRENT - len(self.positions)
            if free <= 0:
                return
            now = time.time()
            candidates = [
                (pair, r) for pair, r in self.last_scores.items()
                if r["action"] == "BUY" and pair not in self.positions
                and now >= self._cooldown_until.get(pair, 0)
            ]
            if not candidates:
                return
            candidates.sort(key=lambda pr: (pr[1]["score"], pr[1]["confidence"]),
                            reverse=True)

            available = self._refresh_balance(force=True)
            for pair, result in candidates:
                free = config.MAX_CONCURRENT - len(self.positions)
                if free <= 0:
                    break
                budget = available / free
                size = (result["confidence"] / 100.0) * budget
                size = min(size, available / (1 + executor.fee_rate()) * 0.999)
                if size < MIN_TRADE_USD:
                    continue
                pos = executor.open_trade(
                    pair, size, result["tp_pct"], result["sl_pct"],
                    market_price=self.feed.last_price_for(pair),
                )
                if pos is None:
                    continue
                strategy.init_trailing(pos)
                self.positions[pair] = pos
                available -= pos["usdc_spent"] * (1 + executor.fee_rate())
                self._log_event(
                    f"{pair} BUY ${pos['usdc_spent']:,.2f} @ ${pos['entry_price']:,.4f}"
                    f" | TP ${pos['tp_price']:,.4f} (+{result['tp_pct']:.2f}%)"
                    f" | SL ${pos['sl_price']:,.4f} (-{result['sl_pct']:.2f}%)",
                    Fore.CYAN,
                )

    # -- status / snapshot ---------------------------------------------------

    def _remaining_seconds(self):
        return max(0.0, config.SESSION_HOURS * 3600 - (time.time() - self.session_start))

    def print_status(self):
        if self.headless:
            return
        scored = [r for r in self.last_scores.values() if r]
        best = max(scored, key=lambda r: r["score"], default=None)
        best_txt = ""
        if best is not None:
            top_pair = next(p for p, r in self.last_scores.items() if r is best)
            best_txt = f" | top {top_pair} {best['score']}/11 {best['regime']}"
        rem = int(self._remaining_seconds())
        profit_color = Fore.GREEN if self.total_profit >= 0 else Fore.RED
        line = (
            f"Scan {len(scored)}/{len(self.pairs)} | "
            f"Open {len(self.positions)}/{config.MAX_CONCURRENT}{best_txt} | "
            f"{profit_color}Profit ${self.total_profit:+.2f}{Style.RESET_ALL} | "
            f"{rem // 3600}h {(rem % 3600) // 60:02d}m left"
        )
        sys.stdout.write("\r\x1b[2K" + line)
        sys.stdout.flush()

    def snapshot(self):
        """Full bot state as JSON-serializable data for the dashboard."""
        with self._pos_lock:
            positions = []
            for pair, pos in self.positions.items():
                price = self.feed.last_price_for(pair)
                live = self._net_pnl(pos, price) if price is not None else 0.0
                positions.append({
                    "pair": pair,
                    "entry_price": pos["entry_price"],
                    "base_size": pos["base_size"],
                    "tp_price": pos["tp_price"],
                    "sl_price": pos["sl_price"],
                    "usdc_spent": pos["usdc_spent"],
                    "live_pnl": live,
                    "age_seconds": int(time.time() - pos["opened_at"]),
                    "bracket_order_id": pos.get("bracket_order_id"),
                })

        scan = []
        for pair in self.pairs:
            r = self.last_scores.get(pair)
            scan.append({
                "pair": pair,
                "price": self.feed.last_price_for(pair),
                "score": r["score"] if r else None,
                "regime": r["regime"] if r else None,
                "action": r["action"] if r else "WAIT",
                "confidence": r["confidence"] if r else 0,
                "tp_pct": r["tp_pct"] if r else 0.0,
                "sl_pct": r["sl_pct"] if r else 0.0,
                "atr_pct": r.get("atr_pct") if r else None,
                "open": pair in {p["pair"] for p in positions},
            })
        scan.sort(key=lambda s: (-(s["score"] if s["score"] is not None else -1),
                                 -s["confidence"]))

        trades = self.wins + self.losses
        balance = self._balance if self._balance is not None else config.CAPITAL
        return {
            "mode": self.mode(),
            "pairs": self.pairs,
            "max_concurrent": config.MAX_CONCURRENT,
            "max_hold_minutes": config.MAX_HOLD_MINUTES,
            "order_type": config.ORDER_TYPE,
            "fee_round_trip_pct": config.ROUND_TRIP_FEE_PCT,
            "fee_rebate_pct": config.FEE_REBATE_PCT,
            "trail_pct": config.TRAIL_PCT,
            "open_count": len(positions),
            "scan": scan,
            "positions": positions,
            "total_profit": self.total_profit,
            "wins": self.wins,
            "losses": self.losses,
            "trades": trades,
            "win_rate": (self.wins / trades * 100.0) if trades else 0.0,
            "balance": balance,
            "capital": config.CAPITAL,
            "profit_target": config.PROFIT_TARGET,
            "session_hours": config.SESSION_HOURS,
            "min_score": config.MIN_SCORE,
            "elapsed_seconds": int(time.time() - self.session_start),
            "remaining_seconds": int(self._remaining_seconds()),
            "stopped": self._stop_event.is_set(),
            "stop_reason": self.stop_reason,
            "events": list(self.events)[:30],
        }

    # -- main loop -----------------------------------------------------------

    def request_stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
        self._stop_event.set()

    def run(self):
        config.validate()
        self._refresh_balance(force=True)
        self._log_event(
            f"Started in {self.mode()} mode | scanning {len(self.pairs)} pairs | "
            f"max {config.MAX_CONCURRENT} open | Capital ${config.CAPITAL:,.2f} | "
            f"Target ${config.PROFIT_TARGET:,.2f} | Min score {config.MIN_SCORE}"
        )
        if not self.headless:
            print(f"{Style.BRIGHT}NEXUS SCALPER — Coinbase Multi-Pair{Style.RESET_ALL}")
            print(
                f"Mode: {self.mode()} | Pairs: {len(self.pairs)} | "
                f"Max open: {config.MAX_CONCURRENT} | Capital: ${config.CAPITAL:,.2f}"
                f" | Target: ${config.PROFIT_TARGET:,.2f} | "
                f"Session: {config.SESSION_HOURS}h | Min score: {config.MIN_SCORE}\n"
            )
        self.feed.start()
        try:
            while not self._stop_event.is_set():
                loop_start = time.time()

                if time.time() - self.session_start >= config.SESSION_HOURS * 3600:
                    self.request_stop("SESSION TIME limit reached")
                    break

                self.scan()
                self.manage_positions()
                self.open_new_trades()
                self._refresh_balance()
                self.print_status()

                elapsed = time.time() - loop_start
                self._stop_event.wait(max(0.05, STATUS_INTERVAL_SECONDS - elapsed))
        except KeyboardInterrupt:
            self.request_stop("Stopped by user (Ctrl+C)")
        finally:
            self.shutdown()

    def shutdown(self):
        self.feed.stop()
        with self._pos_lock:
            for pair in list(self.positions):
                pos = self.positions[pair]
                if config.PAPER:
                    price = self.feed.last_price_for(pair)
                    if price is not None:
                        self._close(pair, price, "SHUTDOWN")
                else:
                    self._log_event(
                        f"{pair} position left on Coinbase, protected by bracket "
                        f"{pos.get('bracket_order_id')} (TP ${pos['tp_price']:,.4f} / "
                        f"SL ${pos['sl_price']:,.4f})", Fore.YELLOW,
                    )
        self._refresh_balance(force=True)
        self.print_summary()

    def print_summary(self):
        if self.headless:
            return
        elapsed = int(time.time() - self.session_start)
        trades = self.wins + self.losses
        win_rate = (self.wins / trades * 100.0) if trades else 0.0
        profit_color = Fore.GREEN if self.total_profit >= 0 else Fore.RED
        print(f"\n\n{Style.BRIGHT}=== SESSION SUMMARY ==={Style.RESET_ALL}")
        print(f"Reason stopped:  {self.stop_reason or 'n/a'}")
        print(f"Duration:        {elapsed // 3600}h {(elapsed % 3600) // 60:02d}m "
              f"{elapsed % 60:02d}s")
        print(f"Trades:          {trades} ({self.wins} wins / {self.losses} losses)")
        print(f"Win rate:        {win_rate:.1f}%")
        print(f"{profit_color}Net profit:      ${self.total_profit:+.2f}"
              f"{Style.RESET_ALL}")


def main():
    parser = argparse.ArgumentParser(description="NEXUS SCALPER Coinbase bot")
    parser.add_argument(
        "--simulate", action="store_true",
        help="run with an offline random-walk price feed (no network/keys)",
    )
    parser.add_argument(
        "--log-level", default="WARNING",
        help="logging level (DEBUG/INFO/WARNING/ERROR)",
    )
    args = parser.parse_args()

    colorama_init()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    bot = NexusBot(simulate=args.simulate)
    bot.run()


if __name__ == "__main__":
    main()
