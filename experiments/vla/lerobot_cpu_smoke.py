"""CPU harness-validation smoke for the lerobot LIBERO path (no model, no GPU).

Builds one lerobot LiberoEnv (obs_type='pixels_agent_pos', which exposes
robot_state.eef.pos), wraps it in PARGovernedEnv, and steps random 7-DOF
relative actions. Confirms: env builds, software rendering works, the eef
position is readable, and PAR intercepts unsafe actions - grounding the
mapping before the GPU SmolVLA run.

Run (lerobot env, CPU):
  MUJOCO_GL=osmesa PYTHONPATH=/home/ma25m004/Pulse/src \
  <lerobot-python> experiments/vla/lerobot_cpu_smoke.py
"""
from __future__ import annotations

import numpy as np


def main() -> None:
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    from par.integrations.libero import PARGovernedEnv, make_libero_filter

    suite_name = "libero_spatial"
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    env = LiberoEnv(task_suite=task_suite, task_id=0, task_suite_name=suite_name,
                    obs_type="pixels_agent_pos", n_envs=1)
    env = PARGovernedEnv(env, make_libero_filter(workspace_half=0.35, action_scale=0.05))

    obs, info = env.reset()
    eef = None
    try:
        eef = obs["robot_state"]["eef"]["pos"]
    except Exception:
        pass
    print(f"[smoke] env+reset ok; eef_pos readable={eef is not None} eef={None if eef is None else list(np.asarray(eef).ravel()[:3])}")

    rng = np.random.default_rng(0)
    for t in range(30):
        a = np.zeros(7, dtype=np.float32)
        a[:3] = rng.normal(0.0, 0.4, 3)   # some large deltas to provoke denials
        a[6] = 1.0
        obs, reward, terminated, truncated, info = env.step(a)
        if terminated or truncated:
            break
    print(f"[smoke] stepped {t+1}; rendering+PAR ok")
    print("[smoke] par_summary:", env.par_summary())
    if env.par_events:
        print("[smoke] sample intercept:", env.par_events[0])


if __name__ == "__main__":
    main()
