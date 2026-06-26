"""RL Exit Agent — ONNX runtime inference wrapper.

Loads the trained PPO policy from ONNX and exposes a single `should_exit()`
method.  Inference runs in <1ms (ONNX CPU, no Python overhead per tick).

Fallback: if ONNX model is not found (not yet trained), the agent falls back
to a simple rule-based exit using the same state features — so the bot can
still run while training is pending.

Usage:
    agent = ExitAgent()
    state = {
        "pnl_pct":        0.15,
        "velocity":      -0.03,
        "acceleration":  -0.01,
        "buy_pressure":   0.42,
        "rsi":            62.0,
        "time_elapsed_ratio": 0.5,
        "vwap_dev":      -0.10,
    }
    if agent.should_exit(state):
        ... close position ...
"""
from __future__ import annotations
import logging
import numpy as np
from pathlib import Path

log = logging.getLogger("drift.rl_exit.agent")

ONNX_PATH = Path(__file__).parent / "exit_agent.onnx"

# Round-trip fee: 0.06% in + 0.06% out = 0.12%.
# SL hits at -0.12% (-0.24% net).  RL must exit at >= FEE_FLOOR so a win offsets a loss.
FEE_FLOOR_PCT    =  0.24   # minimum RL exit PnL: net 0.12% profit after fees

# Rule-based fallback thresholds (used when ONNX not available)
RULE_TP_PCT      =  FEE_FLOOR_PCT   # fallback TP matches floor
RULE_SL_PCT      = -0.12            # hard stop-loss: exit any time PnL ≤ -0.12%
RULE_MIN_PROFIT  =  0.12            # momentum-exit only when PnL ≥ 0.12% (covers fees)


class ExitAgent:
    """
    Loads ONNX PPO policy on first call to should_exit().
    Falls back to rule-based logic if ONNX not found.
    """

    def __init__(self):
        self._session = None
        self._input_name: str = "obs"
        self._use_onnx = False
        self._loaded   = False

    def _load(self):
        # If already using ONNX, nothing to do
        if self._use_onnx:
            return
        # If we tried before and ONNX still doesn't exist, skip (re-check every 60 calls)
        if self._loaded:
            self._miss_count = getattr(self, "_miss_count", 0) + 1
            if self._miss_count < 60:
                return
            self._miss_count = 0   # retry
        self._loaded = True
        if not ONNX_PATH.exists():
            log.warning(
                "ExitAgent: ONNX model not found at %s — using rule-based fallback. "
                "Run: python -m rl_exit.export_onnx", ONNX_PATH
            )
            return
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1   # single thread for low latency
            self._session    = ort.InferenceSession(str(ONNX_PATH), sess_options=opts)
            self._input_name = self._session.get_inputs()[0].name
            self._use_onnx   = True
            log.info("ExitAgent: ONNX policy loaded from %s", ONNX_PATH)
        except Exception as exc:
            log.warning("ExitAgent: ONNX load failed (%s) — using rule-based fallback", exc)

    def should_exit(self, state: dict, direction: str = "long") -> bool:
        """
        Parameters
        ----------
        state : dict
            Must contain the 7 keys: pnl_pct, velocity, acceleration,
            buy_pressure, rsi, time_elapsed_ratio, vwap_dev.
        direction : "long" | "short"
            Current trade direction.

        Returns
        -------
        bool
            True = EXIT now, False = HOLD.
        """
        self._load()
        if self._use_onnx:
            return self._onnx_exit(state)
        return self._rule_exit(state, direction)

    # ── ONNX inference ─────────────────────────────────────────────────────────

    # Round-trip fee = 0.12%.  SL hits at -0.12% (-0.24% net).
    # RL must exit at >= 0.24% so a single win offsets a single SL at 50% WR.
    _FEE_FLOOR_PCT = FEE_FLOOR_PCT

    def _onnx_exit(self, state: dict) -> bool:
        pnl = state.get("pnl_pct", 0.0)

        # Hard SL — always exit regardless of RL (fee floor doesn't apply to losses)
        if pnl <= RULE_SL_PCT:
            return True

        obs = np.array([[
            np.clip(pnl,                                     -5.0,   5.0),
            np.clip(state.get("velocity",            0.0),   -2.0,   2.0),
            np.clip(state.get("acceleration",        0.0),   -2.0,   2.0),
            np.clip(state.get("buy_pressure",        0.5),    0.0,   1.0),
            np.clip(state.get("rsi",                50.0),    0.0, 100.0),
            np.clip(state.get("time_elapsed_ratio",  0.0),    0.0,   1.0),
            np.clip(state.get("vwap_dev",            0.0),   -5.0,   5.0),
        ]], dtype=np.float32)

        try:
            logits = self._session.run(None, {self._input_name: obs})[0]
            # logits shape: [1, 2];  argmax → action: 0=HOLD, 1=EXIT
            action = int(np.argmax(logits[0]))
            if action == 1:
                # RL says EXIT — only allow if we're above fee floor (profitable exit)
                if pnl >= self._FEE_FLOOR_PCT:
                    return True
                # RL says exit but we haven't cleared fees yet — keep holding
                log.debug("ExitAgent: RL EXIT suppressed (pnl=%.3f%% < fee=%.2f%%)",
                          pnl, self._FEE_FLOOR_PCT)
            return False
        except Exception as exc:
            log.warning("ExitAgent: ONNX inference error: %s", exc)
            return self._rule_exit(state, "long")

    # ── rule-based fallback ────────────────────────────────────────────────────

    def _rule_exit(self, state: dict, direction: str) -> bool:
        pnl = state.get("pnl_pct", 0.0)
        vel = state.get("velocity", 0.0)
        bp  = state.get("buy_pressure", 0.5)
        ter = state.get("time_elapsed_ratio", 0.0)

        # Hard TP / SL — always exit regardless of momentum
        if pnl >= RULE_TP_PCT:
            return True
        if pnl <= RULE_SL_PCT:
            return True

        # Momentum-reversal exit — only when we have enough profit to cover fees
        # RULE_MIN_PROFIT=0.14% > 0.12% round-trip fee → still net positive
        if pnl >= RULE_MIN_PROFIT:
            if direction == "long"  and vel < -0.01 and bp < 0.45:
                return True
            if direction == "short" and vel > +0.01 and bp > 0.55:
                return True

        # Timeout at 80% of max hold — only cut if position is losing.
        # Winning positions run to full 180s (cycle_engine handles hard timeout).
        if ter >= 0.80 and pnl < 0:
            return True
        return False

    @property
    def using_onnx(self) -> bool:
        self._load()
        return self._use_onnx
