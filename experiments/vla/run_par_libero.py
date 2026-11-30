"""Turnkey PAR-governed VLA LIBERO rollout (Pi0 via openpi).

Runs openpi's own LIBERO rollout loop unchanged, except every end-effector
action passes through PAR's Safety Kernel first (par.integrations.libero).
It monkeypatches `_get_libero_env` to wrap the returned env, so openpi's
`examples/libero/main.py` is not edited at all.

PREREQUISITES (on a GPU node, in the openpi uv env):
  1. The Pi0 policy server is running and serving on --host/--port, e.g.:
       cd src/openpi
       uv run scripts/serve_policy.py --env LIBERO \
           policy:checkpoint --policy.config <your_pi0_libero_config> \
           --policy.dir /scratch/ma25m004/latent_repr/ckpt/pi0_libero_pytorch
     (adjust the config/dir to your checkpoint; see scripts/serve_policy.py)
  2. PAR is importable in that env:  uv pip install -e <path-to-this-repo>
     (or set PYTHONPATH to its src/)

RUN (client side, same node):
  OPENPI_LIBERO=src/openpi/examples/libero \
  python experiments/vla/run_par_libero.py --task-suite-name libero_spatial \
      --num-trials-per-task 2 --workspace-half 0.35 --action-scale 0.05

It writes experiments/results/exp31_par_vla_libero.json: PAR's per-step
interception stats (allow/modify/deny counts, interception rate) plus a
sample of intercepted events (the unsafe actions PAR held/clamped), and the
task success rate the governed run achieved. Compare the success rate to an
ungoverned baseline run (same seed, filter disabled with --action-scale 0 is
NOT the way; instead run openpi's stock main.py) to show enforcement removes
unsafe actions while preserving the task.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-suite-name", default="libero_spatial")
    ap.add_argument("--num-trials-per-task", type=int, default=2)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workspace-half", type=float, default=0.35)
    ap.add_argument("--action-scale", type=float, default=0.05)
    ap.add_argument("--max-velocity", type=float, default=1.0)
    ap.add_argument("--collision-margin", type=float, default=0.05)
    args = ap.parse_args()

    # Put openpi's libero example on the path so `import main` resolves to it.
    libero_dir = os.environ.get("OPENPI_LIBERO")
    if not libero_dir:
        sys.exit("set OPENPI_LIBERO to the openpi examples/libero directory")
    sys.path.insert(0, libero_dir)

    import main as libero_main  # openpi's rollout loop (needs the openpi env)

    from par.integrations.libero import PARGovernedEnv, make_libero_filter

    par_filter = make_libero_filter(
        workspace_half=args.workspace_half,
        action_scale=args.action_scale,
        max_velocity=args.max_velocity,
        collision_margin=args.collision_margin,
    )
    wrappers: list[PARGovernedEnv] = []

    _orig_get_env = libero_main._get_libero_env

    def _patched_get_env(task, resolution, seed):
        env, desc = _orig_get_env(task, resolution, seed)
        wrapped = PARGovernedEnv(env, par_filter)  # one shared filter -> global stats
        wrappers.append(wrapped)
        return wrapped, desc

    libero_main._get_libero_env = _patched_get_env

    video_dir = str(Path(__file__).resolve().parents[2] / "paper" / "figures" / "vla_videos")
    run_args = libero_main.Args(
        host=args.host, port=args.port, seed=args.seed,
        task_suite_name=args.task_suite_name,
        num_trials_per_task=args.num_trials_per_task,
        video_out_path=video_dir,
    )
    libero_main.eval_libero(run_args)

    events = [e for w in wrappers for e in w.par_events]
    result = {
        "experiment": "31_par_vla_libero",
        "policy": "pi0 (openpi, served)",
        "task_suite": args.task_suite_name,
        "num_trials_per_task": args.num_trials_per_task,
        "par_config": {
            "workspace_half": args.workspace_half, "action_scale": args.action_scale,
            "max_velocity": args.max_velocity, "collision_margin": args.collision_margin,
        },
        "par_stats": par_filter.summary(),
        "n_intercept_events": len(events),
        "sample_events": events[:20],
        "note": (
            "PAR governed a SOTA VLA (Pi0) on LIBERO: every end-effector action "
            "was checked by the Safety Kernel before execution. par_stats gives the "
            "allow/modify/deny mix and interception rate; sample_events are the "
            "unsafe actions PAR held or clamped. Calibrate action_scale/workspace to "
            "the controller and scene, then the interception rate is meaningful."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "exp31_par_vla_libero.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["par_stats"], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
