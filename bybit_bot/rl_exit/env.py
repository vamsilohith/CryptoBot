"""gymnasium.Env simulating a single live trade for PPO training.

The agent observes the market every 5-second micro-bar and decides:
    0 = HOLD  (stay in trade, let profit run)
    1 = EXIT  (close position now)

Episode lifecycle:
    reset() — pick a random entry bar from historical data
    step()  — advance one 5-second bar; agent acts; compute reward
    done    — when EXIT is chosen OR max_bars reached OR SL breached

State vector (7 floats):
    [pnl_pct, velocity, acceleration, buy_pressure, rsi, time_elapsed_ratio, vwap_dev]

Reward:
    HOLD:    delta_pnl (change in PnL this bar — gives gradient every step)
    EXIT:    net_pnl_pct (after deducting fees)
    SL hit:  pnl - FEE_PCT (forced exit, strongly negative)
    Timeout: pnl - FEE_PCT - TIMEOUT_PENALTY

Usage:
    env = ExitEnv(bars_by_symbol)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""
from __future__ import annotations
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Fees: 0.06% taker in + 0.06% taker out = 0.12% round trip (OKX taker)
FEE_PCT         = 0.12 / 100
SL_PCT          = 0.15 / 100   # stop loss — forced exit, negative reward
MAX_BARS        = 60            # 60 × 5s = 5 minutes max hold per episode
TIMEOUT_PENALTY = 0.05 / 100   # small negative for running out of time

N_FEATURES = 7   # must match state vector below


class ExitEnv(gym.Env):
    """
    Parameters
    ----------
    bars_by_symbol : dict[str, list[dict]]
        Historical micro-bars per symbol (from MultiBarEngine).
        Each bar must have: velocity, acceleration, buy_pressure, rsi, vwap_dev, close
    direction : "long" | "short" | "random"
        Trade direction. "random" samples each episode.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        bars_by_symbol: dict[str, list[dict]],
        direction: str = "random",
    ):
        super().__init__()
        self._all_bars: list[dict] = []
        for bars in bars_by_symbol.values():
            self._all_bars.extend(bars)

        if len(self._all_bars) < MAX_BARS + 10:
            raise ValueError(f"Need at least {MAX_BARS + 10} bars for training, got {len(self._all_bars)}")

        self._direction = direction

        self.observation_space = spaces.Box(
            low  = np.array([-5.0, -2.0, -2.0,  0.0,   0.0, 0.0, -5.0], dtype=np.float32),
            high = np.array([ 5.0,  2.0,  2.0,  1.0, 100.0, 1.0,  5.0], dtype=np.float32),
            dtype = np.float32,
        )
        self.action_space = spaces.Discrete(2)  # 0=HOLD, 1=EXIT

        # Episode state
        self._bars: list[dict] = []
        self._step_idx: int = 0
        self._entry_price: float = 0.0
        self._direction_ep: str = "long"
        self._prev_pnl: float = 0.0

    # ── gym interface ──────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = len(self._all_bars) - MAX_BARS - 1
        start = random.randint(0, max_start)
        self._bars = self._all_bars[start: start + MAX_BARS + 1]
        self._step_idx = 0
        self._entry_price = self._bars[0]["close"]
        self._prev_pnl = 0.0
        self._direction_ep = (
            random.choice(["long", "short"])
            if self._direction == "random"
            else self._direction
        )
        return self._obs(), {}

    def step(self, action: int):
        bar  = self._bars[self._step_idx]
        cur  = bar["close"]
        pnl  = self._pnl(cur)

        # Delta PnL this bar — used as shaped reward for HOLD
        delta_pnl = pnl - self._prev_pnl
        self._prev_pnl = pnl

        terminated = False
        truncated  = False

        # Stop-loss check (forced exit)
        if pnl <= -SL_PCT:
            reward     = pnl - FEE_PCT
            terminated = True
        elif action == 1:  # EXIT
            net = pnl - FEE_PCT
            TARGET = 2 * FEE_PCT   # 0.24% — exit must cover fee + offset one SL loss
            if pnl >= TARGET:
                # Truly profitable exit: reward scales with net gain
                reward = net
            elif pnl > 0:
                # Covers fee but not the SL math — small positive, not penalised
                reward = net * 0.5
            else:
                # Below breakeven: strongly penalise to teach fee is hard floor
                reward = net * 3.0
            terminated = True
        elif self._step_idx >= MAX_BARS - 1:  # timeout
            reward    = pnl - FEE_PCT - TIMEOUT_PENALTY
            truncated = True
        else:
            # Per-step shaping: positive when position gaining, negative when losing.
            # Gives gradient signal every bar so agent learns WHEN to hold vs exit.
            reward = delta_pnl

        self._step_idx += 1

        obs  = self._obs() if not (terminated or truncated) else np.zeros(N_FEATURES, np.float32)
        return obs, float(reward), terminated, truncated, {"pnl": pnl}

    def render(self):
        pass

    # ── internal ───────────────────────────────────────────────────────────────

    def _pnl(self, current_price: float) -> float:
        if self._entry_price <= 0:
            return 0.0
        raw = (current_price - self._entry_price) / self._entry_price
        return raw if self._direction_ep == "long" else -raw

    def _obs(self) -> np.ndarray:
        bar  = self._bars[self._step_idx]
        pnl  = self._pnl(bar["close"])
        time_ratio = self._step_idx / MAX_BARS
        obs = np.array([
            np.clip(pnl * 100,                                -5.0,  5.0),   # pnl_pct
            np.clip(bar.get("velocity",     0.0),             -2.0,  2.0),   # velocity
            np.clip(bar.get("acceleration", 0.0),             -2.0,  2.0),   # acceleration
            np.clip(bar.get("buy_pressure", 0.5),              0.0,  1.0),   # buy_pressure
            np.clip(bar.get("rsi",         50.0),              0.0, 100.0),  # rsi
            np.clip(time_ratio,                                0.0,  1.0),   # time_elapsed_ratio
            np.clip(bar.get("vwap_dev",     0.0),             -5.0,  5.0),   # vwap_dev
        ], dtype=np.float32)
        return obs
