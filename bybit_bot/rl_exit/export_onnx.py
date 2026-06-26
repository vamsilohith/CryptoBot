"""Export saved SB3 PPO checkpoint to ONNX — run after training completes.

Usage:
    python -m rl_exit.export_onnx
"""
import sys
import logging
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows to avoid cp1252 emoji crashes
if sys.stdout.encoding != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("drift.rl_exit.export")

CKPT_PATH = Path(__file__).parent / "exit_agent_ckpt"
ONNX_PATH = Path(__file__).parent / "exit_agent.onnx"
N_FEATURES = 7


def export():
    import torch
    import torch.nn as nn
    from stable_baselines3 import PPO

    if not CKPT_PATH.with_suffix(".zip").exists():
        log.error("Checkpoint not found at %s — run training first", CKPT_PATH)
        return

    log.info("Loading checkpoint from %s", CKPT_PATH)
    # Load without env — only policy weights needed for inference/export
    model = PPO.load(str(CKPT_PATH))
    log.info("Checkpoint loaded — exporting to ONNX")

    policy = model.policy
    policy.eval()

    dummy = torch.zeros(1, N_FEATURES, dtype=torch.float32)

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
            opset_version = 11,
        )

    size_kb = ONNX_PATH.stat().st_size // 1024
    log.info("ONNX saved to %s (%d KB)", ONNX_PATH, size_kb)

    # Quick sanity check
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX_PATH))
    out  = sess.run(None, {"obs": dummy.numpy()})[0]
    action = int(out[0].argmax())
    log.info("Inference check: obs=zeros -> action=%d (0=HOLD, 1=EXIT)", action)
    log.info("Export complete — bot will auto-load on next bar.")


if __name__ == "__main__":
    export()
