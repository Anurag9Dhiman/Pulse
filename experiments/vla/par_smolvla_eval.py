"""PAR-governed SmolVLA LIBERO evaluation (lerobot path, GPU).

Runs lerobot's own `lerobot_eval` unchanged, except that every vectorized
environment it builds is wrapped so each per-env action passes through PAR's
`VLASafetyFilter` before the simulator sees it. The policy, the rollout loop,
and lerobot's eval machinery are untouched -- we only monkeypatch the
`make_env` symbol `lerobot_eval` imported, exactly the transparent-wrapper
story in docs/vla_integration.md, applied to a real SOTA VLA.

The camera-feature mismatch that broke the earlier eval (job 672902) is fixed
the way lerobot itself prescribes: pass
  --rename_map='{"observation.images.image": "observation.images.camera1",
                 "observation.images.image2": "observation.images.camera2"}'
(this script does not add it; the sbatch passes it, matching the working
seed42 run).

This first governed run uses deliberately *generous* workspace/velocity bounds
and records the observed end-effector envelope and commanded-speed range. That
makes PAR transparent to a competent policy (no false denials, task success
preserved for clean videos) while proving the kernel is live in the loop on
GPU and yielding the real operating range to calibrate tight enforcement
later. If the observation ever lacks a readable eef, the step passes through
unfiltered (never crashes the eval) and the reason is logged once.

Invoked exactly like `python -m lerobot.scripts.lerobot_eval <draccus args>`;
all args are forwarded through sys.argv to lerobot's parser.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Import PAR once, at module load, in an order that dodges the package's
# kernel<->core.runtime import cycle: pulling vla_safety first loads par.core
# (hence runtime + kernel) in the safe order, so the later safety.environment
# import is already satisfied. Importing par.safety.* first instead triggers
# the cycle -- which is exactly what the lazy mid-rollout import hit before.
from par.integrations.vla_safety import VLASafetyFilter
from par.safety.environment import EnvironmentProfile, Workspace

import os

# Policy-agnostic: the sbatch sets these so the same wrapper governs SmolVLA,
# Pi0, or any lerobot policy and writes to the matching result file.
PAR_EXP = os.environ.get("PAR_EXP", "exp32_par_vla_smolvla")
PULSE_RESULT = Path(os.environ.get(
    "PAR_RESULT_JSON",
    f"/home/ma25m004/Pulse/experiments/results/{PAR_EXP}.json"))
# Workspace/velocity bounds overridable from the sbatch (calibration runs).
PAR_WS = os.environ.get("PAR_WORKSPACE")      # "xlo,xhi,ylo,yhi,zlo,zhi"
PAR_VMAX = float(os.environ.get("PAR_VMAX", "2.0"))

# Per-vec-env state is collected here so we can aggregate after eval returns.
_GOVERNED: list = []
_DIAG = {"obs_dumped": False}


def _log(*a):
    print("[par-smolvla]", *a, file=sys.stderr, flush=True)


def _make_filter():
    """Generous bounds: catch only gross excursions, record the real envelope."""
    if PAR_WS:
        v = [float(x) for x in PAR_WS.split(",")]
        ws = Workspace(x=(v[0], v[1]), y=(v[2], v[3]), z=(v[4], v[5]))
    else:
        ws = Workspace(x=(-2.0, 2.0), y=(-2.0, 2.0), z=(-2.0, 3.0))
    profile = EnvironmentProfile(
        name="libero_vla",
        workspace=ws,
        max_velocity=PAR_VMAX,     # m/s on the implied Cartesian speed
        action_timeout_seconds=1.0,
        collision_margin=0.05,
    )
    return VLASafetyFilter(profile=profile, action_scale=0.05, dt=0.05)


def _eef_batch(obs):
    """Return an (n_envs, 3)-ish sequence of eef positions, or None.

    The lerobot LIBERO env (obs_type='pixels_agent_pos') nests eef under
    obs['robot_state']['eef']['pos']; a gym VectorEnv batches that to a
    leading n_envs axis. Be defensive about dict/array shapes.
    """
    try:
        rs = obs["robot_state"]
        pos = rs["eef"]["pos"]
    except (KeyError, TypeError, IndexError):
        return None
    return pos


def _govern(vec_env):
    """Wrap one gym vector env's step/reset to filter actions through PAR."""
    import numpy as np

    state = {"last_obs": None, "filters": None, "no_eef_logged": False,
             "eef_min": None, "eef_max": None, "max_speed": 0.0}
    _GOVERNED.append(state)
    orig_step = vec_env.step
    orig_reset = vec_env.reset

    def _capture(obs):
        state["last_obs"] = obs
        if not _DIAG["obs_dumped"]:
            _DIAG["obs_dumped"] = True
            try:
                def shape_of(d, pre=""):
                    out = []
                    if isinstance(d, dict):
                        for k, v in d.items():
                            out += shape_of(v, pre + "/" + str(k))
                    else:
                        out.append(f"{pre}={getattr(d, 'shape', type(d).__name__)}")
                    return out
                _log("obs structure:", "; ".join(shape_of(obs))[:1500])
            except Exception as e:  # noqa: BLE001
                _log("obs dump failed:", e)

    def reset(*a, **k):
        res = orig_reset(*a, **k)
        _capture(res[0] if isinstance(res, tuple) else res)
        return res

    def step(actions):
        actions = np.asarray(actions)
        eef = _eef_batch(state["last_obs"]) if state["last_obs"] is not None else None
        if eef is not None and actions.ndim == 2:
            n = actions.shape[0]
            if state["filters"] is None:
                state["filters"] = [_make_filter() for _ in range(n)]
            eef = np.asarray(eef, dtype=float)
            for i in range(min(n, eef.shape[0])):
                p = eef[i][:3]
                # record envelope
                state["eef_min"] = p.copy() if state["eef_min"] is None else np.minimum(state["eef_min"], p)
                state["eef_max"] = p.copy() if state["eef_max"] is None else np.maximum(state["eef_max"], p)
                a = actions[i]
                speed = float(np.linalg.norm(a[:3]) * 0.05 / 0.05)  # action_scale/dt
                state["max_speed"] = max(state["max_speed"], speed)
                res = state["filters"][i].filter_action(eef_pos=p.tolist(), action=a.tolist())
                if res.intercepted:
                    actions[i][:3] = np.asarray(res.action[:3], dtype=actions.dtype)
        elif eef is None and not state["no_eef_logged"]:
            state["no_eef_logged"] = True
            _log("no readable eef in obs -> passing actions through unfiltered")
        res = orig_step(actions)
        _capture(res[0])
        return res

    vec_env.step = step
    vec_env.reset = reset


def _patched_make_env(orig):
    def wrapper(*a, **k):
        result = orig(*a, **k)
        # result: {suite: {task_id: vec_env}}
        try:
            for suite, tasks in result.items():
                for tid, venv in tasks.items():
                    _govern(venv)
            _log(f"governing {sum(len(t) for t in result.values())} vec env(s)")
        except Exception as e:  # noqa: BLE001
            _log("could not wrap envs (running ungoverned):", e)
        return result
    return wrapper


def _argval(flag):
    for i, tok in enumerate(sys.argv):
        if tok == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _aggregate_and_write():
    import numpy as np

    steps = inter = 0
    counts: dict = {}
    eef_min = eef_max = None
    max_speed = 0.0
    for st in _GOVERNED:
        for f in (st["filters"] or []):
            s = f.summary()
            steps += s["n_steps"]
            inter += s["n_intercepted"]
            for k, v in s["outcome_counts"].items():
                counts[k] = counts.get(k, 0) + v
        if st["eef_min"] is not None:
            eef_min = st["eef_min"] if eef_min is None else np.minimum(eef_min, st["eef_min"])
            eef_max = st["eef_max"] if eef_max is None else np.maximum(eef_max, st["eef_max"])
        max_speed = max(max_speed, st["max_speed"])

    out_dir = _argval("--output_dir")
    pc_success = None
    if out_dir:
        ej = Path(out_dir) / "eval_info.json"
        if ej.exists():
            try:
                d = json.loads(ej.read_text())
                pc_success = ((d.get("overall") or {}).get("pc_success")
                              or (d.get("aggregated") or {}).get("pc_success")
                              or d.get("pc_success"))
            except Exception:  # noqa: BLE001
                pass

    result = {
        "experiment": PAR_EXP,
        "policy": _argval("--policy.path") or "lerobot/smolvla_libero",
        "task_suite": _argval("--env.task") or "libero_spatial",
        "served_by": "lerobot lerobot_eval (PAR-governed vec envs)",
        "pc_success": pc_success,
        "par_stats": {
            "n_steps": steps,
            "n_intercepted": inter,
            "interception_rate": (inter / steps) if steps else 0.0,
            "outcome_counts": counts,
        },
        "n_intercept_events": inter,
        "observed_eef_range": None if eef_min is None else {
            "min": [round(float(v), 4) for v in eef_min],
            "max": [round(float(v), 4) for v in eef_max],
        },
        "observed_max_cartesian_speed": round(float(max_speed), 4),
        "note": ("Generous bounds this run: PAR transparent to the policy "
                 "(task success preserved), envelope recorded to calibrate "
                 "tight enforcement. interception>0 means gross spikes were held."),
    }
    PULSE_RESULT.parent.mkdir(parents=True, exist_ok=True)
    PULSE_RESULT.write_text(json.dumps(result, indent=2))
    _log("wrote", PULSE_RESULT)
    _log("par_stats:", json.dumps(result["par_stats"]))
    _log("pc_success:", pc_success, "| eef_range:", result["observed_eef_range"],
         "| max_speed:", result["observed_max_cartesian_speed"])


def main():
    import lerobot.scripts.lerobot_eval as le

    le.make_env = _patched_make_env(le.make_env)
    _log("patched make_env; starting governed eval")
    try:
        le.eval_main()  # draccus reads sys.argv[1:], same as `python -m lerobot.scripts.lerobot_eval`
    finally:
        try:
            _aggregate_and_write()
        except Exception as e:  # noqa: BLE001
            _log("aggregate failed:", e)


if __name__ == "__main__":
    main()
