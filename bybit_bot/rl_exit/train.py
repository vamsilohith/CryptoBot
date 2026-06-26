"""Train PPO exit agent on historical OKX micro-bar data, then export to ONNX.

Run once (or periodically):
    python -m bybit_bot.rl_exit.train

What this script does:
    1. Fetch 7 days of historical OKX 1m OHLCV for each symbol
    2. Synthesise micro-bars by sampling/interpolating to 5-second resolution
    3. Train PPO on ExitEnv for 500k timesteps
    4. Export policy network to ONNX (bybit_bot/rl_exit/exit_agent.onnx)

The ONNX model accepts float32[1,7] and returns float32[1,2] (action logits).
agent.py wraps this for <1ms inference.
"""
from __future__ import annotations
import os
import json
import logging
import time
import numpy as np
from pathlib import Path

log = logging.getLogger("drift.rl_exit.train")

SYMBOLS    = ["BTC", "ETH", "SOL", "DOGE", "XRP"]
INST_MAP   = {
    "BTC":  "BTC-USDT-SWAP",
    "ETH":  "ETH-USDT-SWAP",
    "SOL":  "SOL-USDT-SWAP",
    "DOGE": "DOGE-USDT-SWAP",
    "XRP":  "XRP-USDT-SWAP",
}
ONNX_PATH  = Path(__file__).parent / "exit_agent.onnx"
TOTAL_TIMESTEPS = 1_000_000
N_ENVS     = 8   # parallel vectorised environments for faster training


def fetch_okx_1m_bars(symbol: str, days: int = 7) -> list[dict]:
    """Fetch up to `days` of 1m candles from OKX REST API (paginated)."""
    import requests, time as _time
    inst_id = INST_MAP[symbol]
    target  = days * 24 * 60
    results: list[dict] = []
    before  = ""

    while len(results) < target:
        url = (
            f"https://www.okx.com/api/v5/market/history-candles"
            f"?instId={inst_id}&bar=1m&limit=300"
            + (f"&before={before}" if before else "")
        )
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json().get("data", [])
        if not data:
            break
        for row in data:
            results.append({
                "ts":     int(row[0]) / 1000,
                "open":   float(row[1]),
                "high":   float(row[2]),
                "low":    float(row[3]),
                "close":  float(row[4]),
                "volume": float(row[5]),
            })
        before = data[-1][0]
        if len(data) < 300:
            break
        _time.sleep(0.2)

    results.sort(key=lambda b: b["ts"])
    log.info("Fetched %d 1m bars for %s", len(results), symbol)
    return results


def bars_1m_to_micro(bars_1m: list[dict], bars_per_min: int = 12) -> list[dict]:
    """Interpolate 1m bars into synthetic 5-second micro-bars.

    For each 1m bar we create 12 synthetic 5s bars using a simple linear walk
    from open to close, distributing volume evenly.  This is a rough but usable
    approximation for PPO training — the agent learns exit timing patterns.
    """
    from collections import deque

    micro = []
    prev_close = 0.0
    vel_history: deque[float] = deque(maxlen=6)

    for bar in bars_1m:
        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        vol_per = v / bars_per_min if bars_per_min > 0 else 0.0

        for i in range(bars_per_min):
            t = i / bars_per_min  # 0 … 1
            # simple parabolic price walk through H or L depending on direction
            if c >= o:
                peak = h
            else:
                peak = l

            # quadratic: touches peak at t=0.5
            price = o + (peak - o) * 4 * t * (1 - t) + (c - peak) * t
            price = max(price, 1e-9)

            # velocity: % change vs 5 bars ago (in micro-bar time)
            vel_now = (price - prev_close) / prev_close * 100 if prev_close > 0 else 0.0
            vel_history.append(vel_now)
            velocity = sum(vel_history) / len(vel_history)
            prev_vel = (list(vel_history)[-2] if len(vel_history) >= 2 else 0.0)
            acceleration = velocity - prev_vel

            micro.append({
                "ts":           bar["ts"] + i * 5,
                "open":         o if i == 0 else prev_close,
                "high":         price,
                "low":          price,
                "close":        price,
                "volume":       vol_per,
                "velocity":     velocity,
                "acceleration": acceleration,
                "buy_pressure": 0.5 + 0.1 * (1 if c > o else -1),
                "rsi":          50.0 + 20 * (velocity / 0.1 if abs(velocity) < 0.1 else (1 if velocity > 0 else -1)),
                "vwap_dev":     (price - o) / o * 100,
            })
            prev_close = price

    return micro


def train():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("=== RL Exit Agent Training ===")

    # 1. Fetch history
    bars_by_symbol: dict[str, list[dict]] = {}
    for sym in SYMBOLS:
        try:
            raw = fetch_okx_1m_bars(sym, days=7)
            bars_by_symbol[sym] = bars_1m_to_micro(raw)
            log.info("%s: %d micro-bars synthesised", sym, len(bars_by_symbol[sym]))
        except Exception as exc:
            log.warning("Failed to fetch %s: %s — skipping", sym, exc)

    if not bars_by_symbol:
        log.error("No data fetched — abort")
        return

    # 2. Build env
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from .env import ExitEnv

    def make_env():
        return ExitEnv(bars_by_symbol, direction="random")

    log.info("Building %d vectorised envs…", N_ENVS)
    vec_env = make_vec_env(make_env, n_envs=N_ENVS)
    # Normalise rewards to unit variance so value network can learn
    # across the 120x scale mismatch between delta_pnl steps and terminal fee.
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=0.99)

    # 3. Train PPO
    model = PPO(
        policy         = "MlpPolicy",
        env            = vec_env,
        learning_rate  = 1e-4,    # halved from 3e-4 to prevent clip_fraction>0.3
        n_steps        = 1024,    # shorter rollouts = fresher advantage estimates
        batch_size     = 64,
        n_epochs        = 5,      # fewer epochs per rollout to prevent over-optimising
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.001,   # 0.01 dominated policy gradient 58x — reduced
        verbose         = 1,
        policy_kwargs   = dict(net_arch=[64, 64]),
    )
    log.info("Training PPO for %d timesteps…", TOTAL_TIMESTEPS)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    log.info("Training finished in %.0f s", time.time() - t0)

    # Save SB3 checkpoint before ONNX export so model isn't lost if export fails
    ckpt_path = ONNX_PATH.parent / "exit_agent_ckpt"
    model.save(str(ckpt_path))
    log.info("Checkpoint saved to %s", ckpt_path)

    # 4. Export to ONNX
    _export_onnx(model)
    log.info("ONNX model saved to %s", ONNX_PATH)


def _export_onnx(model):
    """Export SB3 PPO policy to ONNX for fast inference."""
    import torch
    import torch.nn as nn

    # Extract the policy network (actor)
    policy = model.policy
    policy.eval()

    dummy = torch.zeros(1, 7, dtype=torch.float32)

    class ActorOnly(nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.mlp_extractor = policy.mlp_extractor
            self.action_net    = policy.action_net

        def forward(self, obs):
            latent_pi, _ = self.mlp_extractor(obs)
            return self.action_net(latent_pi)

    actor = ActorOnly(policy)
    actor.eval()

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            actor,
            dummy,
            str(ONNX_PATH),
            input_names   = ["obs"],
            output_names  = ["action_logits"],
            dynamic_axes  = {"obs": {0: "batch_size"}},
            opset_version = 11,   # legacy exporter — no onnxscript required
        )


if __name__ == "__main__":
    train()
