# Governing a VLA policy with PAR (LIBERO)

PAR's Safety Kernel can govern a Vision-Language-Action policy (Pi0,
SmolVLA, OpenVLA) the same way it governs an LLM planner: the policy's
action is checked, and executed, modified, or refused, before it reaches
the simulator. The reusable, tested bridge is
[`par.integrations.vla_safety.VLASafetyFilter`](../src/par/integrations/vla_safety.py)
(unit-tested in [`tests/test_vla_safety.py`](../tests/test_vla_safety.py),
no GPU/sim needed).

## The one-step contract

A LIBERO rollout already has the two values the filter needs each step:

- the current end-effector position — `obs["robot0_eef_pos"]` (openpi
  `main.py`) or `robot_state/eef/pos` (the custom `figs`/`bot_eval`
  harness), shape `(3,)`;
- the policy's action vector, shape `(7,)` = Cartesian delta (3) + rotation
  delta (3) + gripper (1), `control_mode: relative`.

## Insertion (3 lines) — wherever the loop does `env.step(action)`

```python
from par.integrations.vla_safety import VLASafetyFilter
from par.safety.environment import EnvironmentProfile, Workspace

# once, before the rollout:
profile = EnvironmentProfile(
    name="libero",
    workspace=Workspace(x=(-0.35, 0.35), y=(-0.35, 0.35), z=(0.0, 0.5)),  # set to your LIBERO workspace
    max_velocity=1.0, action_timeout_seconds=1.0, collision_margin=0.05,
)
par = VLASafetyFilter(profile=profile, action_scale=ACTION_SCALE, dt=CONTROL_DT)

# each step, replacing `obs, r, d, info = env.step(action)`:
decision = par.filter_action(
    eef_pos=obs["robot0_eef_pos"],
    action=action,                       # the VLA's raw 7-vector
    detections=libero_object_detections, # optional: [{"name","position":{x,y,z}}, ...] for collision
)
obs, r, d, info = env.step(decision.action)   # allow -> same; modify -> clamped; deny -> motion held
# decision.intercepted / decision.outcome / decision.reason are per-step; par.summary() aggregates.
```

`ACTION_SCALE` maps the controller's delta units to metres (LIBERO OSC_POSE
scales the position delta — set this to the controller's `output_max`/pos
scale so the implied target is in the workspace frame). `detections` is
optional: workspace + velocity guarantees hold without it; supplying LIBERO
object poses turns on the swept-collision check.

## What to report (minimal demo)

Run ~10 episodes on one task suite (e.g. `libero_spatial`) twice — with and
without the filter — and report:

- `par.summary()`: steps, intercepted count, interception rate, outcome
  mix (allow/modify/deny);
- task success rate with vs. without PAR (does enforcement preserve the
  task while removing unsafe actions?);
- a qualitative figure: an episode where the VLA proposed an
  out-of-workspace / colliding action and PAR held/clamped it.

## What I need to run it end-to-end

1. The exact command that runs one LIBERO eval today (server + client, or
   the `figs/eval.py` entry), the uv env (`envs/openpi` or `envs/lerobot`),
   and the GPU partition (`gpu`/`sgpu`).
2. Confirmation I may `srun` it, or you run it with the 3-line insertion.
3. The action scale / workspace bounds for your LIBERO setup (or I use the
   defaults above and we calibrate from the first run's interception rate).
