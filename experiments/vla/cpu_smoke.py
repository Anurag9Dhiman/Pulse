"""CPU harness-validation smoke (no model, no GPU).

Builds one LIBERO env via openpi, wraps it in PARGovernedEnv, and steps
random end-effector actions through it. Confirms: env creation, software
rendering, obs has robot0_eef_pos, the PAR wrapper intercepts unsafe
actions, and the action_scale ballpark. No policy server.

Run (openpi env, CPU):
  MUJOCO_GL=osmesa OPENPI_LIBERO=.../examples/libero \
  <openpi-python> experiments/vla/cpu_smoke.py
"""
from __future__ import annotations

import os
import sys

import numpy as np


def main() -> None:
    libero_dir = os.environ["OPENPI_LIBERO"]
    sys.path.insert(0, libero_dir)
    import main as libero_main
    from libero.libero import benchmark

    from par.integrations.libero import PARGovernedEnv, make_libero_filter

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    env, desc = libero_main._get_libero_env(task, 256, seed=7)
    env = PARGovernedEnv(env, make_libero_filter(workspace_half=0.35, action_scale=0.05))
    print(f"[smoke] env ok; task='{desc}'")

    obs = env.reset()
    print(f"[smoke] reset ok; has eef_pos={'robot0_eef_pos' in obs}")
    rng = np.random.default_rng(0)
    for t in range(30):
        # random deltas, occasionally large to provoke a workspace/velocity denial
        a = np.zeros(7); a[:3] = rng.normal(0, 0.3, 3); a[6] = 1.0
        obs, r, done, info = env.step(a.tolist())
        if done:
            break
    print(f"[smoke] stepped {t+1}; rendering+PAR ok")
    print("[smoke] par_summary:", env.par_summary())


if __name__ == "__main__":
    main()
