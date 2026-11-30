# Pulse — Physical Agent Runtime FRAMEWORK

A hardware-independent runtime that sits between AI reasoning and physical robot
execution: `Observation → Agent → Skill → Safety → Action`.

Includes the core runtime classes, a `RuleBasedPlanner` stand-in, an
`LLMPlanner` (Anthropic tool-use, ReAct-style loop), a mock robot, and a ROS 2
adapter skeleton — so the full loop can be tested without hardware, and swapped
to real ROS 2 / a real LLM once those are available.

## Quickstart

```bash
pip install -e ".[dev]"
par demo                           # live end-to-end demo: golden path + obstacle + re-plan
python examples/basic_loop.py      # RuleBasedPlanner + mock robot, no API key needed
python examples/llm_loop.py        # LLMPlanner (Anthropic) + mock robot, requires ANTHROPIC_API_KEY
python examples/gemini_loop.py     # GeminiPlanner + mock robot, requires GEMINI_API_KEY (free tier)
python examples/safety_demo.py     # Safety Kernel rejecting an out-of-bounds move
python examples/computer_use_loop.py  # delegate a step to CollectiveOS, see below
python examples/webots_loop.py     # drive a real simulated robot (Webots), see below
par doctor
pytest
```

`par demo` is the one to run first: it exercises the full
`Observation → Agent → Skill → Safety → Action` loop live, using a scripted
planner (stands in for the LLM, same way `RuleBasedPlanner` does elsewhere) so
it needs no API key, no ROS 2, and no hardware. It walks through the golden
path (pick, place), then introduces an obstacle mid-task and shows the Safety
Kernel rejecting the planned move and the loop re-planning around it — Use
Case 4 from the spec, running for real, not just described.

## Status

Tracking the 4-week MVP plan. Currently: **Week 4 — Demo Hardening**.

- [x] Core classes: `Observation`, `Action`, `Capability`, `Skill`, `Agent`,
      `Runtime`, `AgentState`
- [x] Pydantic validation
- [x] Capability / Skill registry
- [x] Mock robot
- [x] Structured telemetry logging
- [x] LLM planner (`par[llm]` extra; ReAct-style tool-use loop, `run_task()`
      loops until the model signals `task_complete`)
- [x] Gemini planner (`par[gemini]` extra) — same `Planner` interface, for
      Google's free tier. **Verified live** against the real API: function
      calling, a multi-step pick/place task, and genuine re-planning after a
      Safety Kernel denial (an obstacle blocks the requested waypoint; the model
      receives the denial reason and picks a nearby clear one). Put the key in a
      gitignored `.env` (see `.env.example`); `par doctor` and the examples load
      it automatically.
- [x] ROS 2 adapter — JSON-over-topic mapping is unit-tested; the pub/sub node
      lifecycle itself needs verification on a machine with ROS 2 Jazzy/Humble
      installed (not available in this dev environment)
- [x] Safety Kernel — two-stage Admission + Policy Guard, 4-outcome check
      (allow/modify/deny/escalate), workspace + velocity + collision-margin
      constraints, environment profiles (`simulation` / `real_robot` YAML),
      emergency stop, human-override escalation (safe-default deny), action
      timeouts. A denial feeds back to the planner and the task loop keeps
      going - re-planning, not aborting.
- [x] Basic world-state aggregate (`Runtime.world_state`) for future dashboards
- [x] Camera interface (`par.sensors`) + `MockCamera` — real `USBCamera`
      (`par[camera]` extra) is unverified: no camera hardware in this
      environment
- [x] `par demo` — one repeatable, live, hardware-free demonstration of the
      full loop plus environmental-change re-planning (the Week 4 milestone)
- [ ] Physical robot connection — covered by Week 2's `ROS2Robot`, pending
      actual hardware to point it at (see "Moving to Real Hardware" below)
- [x] Computer-use bridge — `use_computer` capability
      (`par.skills.computer_use`) + `ComputerAugmentedRobot`
      (`par.robots.computer_bridge`, `par[computer]` extra) delegate a
      computer-shaped step of a physical task to CollectiveOS's Navigation
      Agent over its `/robot/ws` endpoint, and return the result to PAR's
      loop. `risk=HIGH`, so it escalates for human approval whenever the active
      profile has `approval_required: true` — CollectiveOS's own `/robot/ws`
      path has no HITL of its own, so this is the compensating gate. Needs
      the `/robot/ws` fix in CollectiveOS (Anurag9Dhiman/CollectiveOS#119). Requires `COLLECTIVEOS_WS_URL` and `COLLECTIVEOS_API_TOKEN`; see
      `examples/computer_use_loop.py`.
- [x] Webots bridge — `WebotsRobot` (`par.robots.webots_bridge`, `par[webots]`
      extra) drives a real physically-simulated e-puck instead of `MockRobot`,
      over a small WebSocket bridge to a Webots extern controller (world +
      controller live in the Reach repo's `webots/` directory, not here).
      Reuses `par.robots.ros2_mapping`'s JSON↔Observation/Action mapping
      unchanged, so the wire schema matches what real ROS 2 would eventually
      carry — only the transport differs. Lets `move`/the Safety Kernel's
      collision-margin denial be watched live instead of only trusted from
      `ActionResult.success`. **Unverified in this environment**: no Webots
      installation here (Homebrew's cask is currently Gatekeeper-disabled on
      macOS); the bridge and mapping logic are unit-tested against a fake
      collaborator. See `examples/webots_loop.py`.

## Writing a Robot Adapter: the Perception Contract

`RobotInterface` is two methods, so any robot can be plugged in. The Safety
Kernel's guarantees, however, are conditional on the observation actually
describing the world — and that condition is now explicit and enforced
rather than assumed. An adapter that does not satisfy it is refused, not
silently trusted.

Three rules, all checked in `par.core.perception`:

**1. Report your position under `position`, with all three axes.** A
missing or malformed position is a denial, not an assumed origin. An
adapter reporting its pose under some other key used to read as
`(0, 0, 0)`, which made every swept-volume check start somewhere the robot
was not — the kernel then certified a path the robot was never going to
take.

```python
robot_state = {"position": {"x": 0.4, "y": -0.2, "z": 0.1}}   # required shape
```

**2. Give every detection a position, or say why it has none.** A
detection the kernel cannot place cannot be avoided, so it is a contract
violation. If something genuinely does not constrain motion — a floor
plane, a 2D-only classification — say so explicitly:

```python
detections = [
    {"name": "crate", "position": {"x": 0.5, "y": 0.0, "z": 0.0}},
    {"name": "floor", "ignore_for_collision": True},     # an explicit claim
]
```

**3. Declare your channels' health. An empty detection list is
ambiguous.** It means either "I looked and the space is clear" or "I could
not look", and those must not get the same verdict. Say which:

```python
from par.core.observation import ChannelReport
from par.core.perception import PERCEPTION, PROPRIOCEPTION

now = datetime.now(timezone.utc)
channels = {
    PROPRIOCEPTION: ChannelReport(available=True, captured_at=now),
    PERCEPTION: ChannelReport(available=False, detail="lidar timed out"),
}
```

`captured_at` is when the world was *sensed*. It is not
`Observation.timestamp`, which is only when the packet was assembled — an
adapter re-serving a cached reading keeps that fresh forever, which is
exactly how a silent ROS 2 topic used to pass as current.

A profile can tighten this further. Both options are off in every shipped
profile, because they express how much a deployment trusts its own sensors
and that is not PAR's choice to make:

```yaml
observation_max_age_seconds: 1.0    # reject readings older than this
require_declared_perception: true   # an adapter that says nothing is treated as blind
```

What is *not* optional: a malformed position, an unplaceable detection, and
a channel reporting its own failure are refused under every profile. Those
are not policy choices — treating them as safe is a bug, and the kernel
denies motion it cannot bound.

## Evaluation & Baselines

The perception contract above is not just an API rule — it is the paper's
central claim, and it is measured. Prior robot guardrails check the *action*
against a world model built from sensors they implicitly **trust**; feed them a
mislabeled pose, a dead sensor re-serving its last frame, or a detection the
scene cannot physically contain, and the action is waved through. PAR makes
sensor integrity a *precondition* of safety and fails closed. The runnable
experiments (`experiments/exp27..30`, scored into `experiments/results/`) show
the gap:

| Experiment | What it shows | Result |
|---|---|---|
| `exp27` perception-fault robustness | Full PAR vs the fail-open ablation (`NoPerceptionContractKernel`) over 5 fault classes + 1 safe control | PAR **0.0** unsafe-exec vs fail-open **1.0** |
| `exp28` external baseline comparison | Faithful reimplementations of **RoboGuard** and **AgentSpec** (which trust observations) on the same faults | baselines let **100%** of unsafe actions through |
| `exp29` SafeAgentBench coverage | Physical-safety subset vs semantic-only tasks | **56/300** physical (the layer PAR targets) vs 244/300 semantic |
| `exp30` LLM recovery (local HF) | Qwen2.5-0.5B / 1.5B planners under a Safety-Kernel denial, reproducing the Ollama finding on a second backend | unsafe-path rate **100% → 0%** after denial feedback |

```bash
python experiments/exp27_perception_fault_robustness.py
python experiments/exp28_external_baseline_comparison.py
python experiments/aggregate_results.py     # one cross-run summary over every result JSON
python experiments/figures/make_figures.py   # render the paper figures
pytest tests/test_evaluation_baselines.py tests/test_vla_safety.py
```

The guarantee is **planner- and policy-independent**: the same kernel governs
the rule-based planner, LLM planners (Ollama *and* transformers), and a
vision-language-action policy (below), unchanged.

## Governing a VLA

`par.integrations.vla_safety.VLASafetyFilter` maps a VLA's 7-DOF end-effector
action through the Safety Kernel (allow / clamp / hold), and
`par.integrations.libero.PARGovernedEnv` wraps a LIBERO environment so the
rollout loop is untouched — the policy, the server, and the loop never know
they are being governed:

```python
env = PARGovernedEnv(env, make_libero_filter())   # the only change to the rollout
```

The wrapper handles both the openpi 4-tuple and the lerobot gymnasium 5-tuple
APIs and is unit-tested (`tests/test_vla_safety.py`). The **live** SmolVLA /
Pi0 rollout on LIBERO is wired (`experiments/vla/`, driven by a manifest-based
autosubmitter with video harvest) but **not yet run**: the cluster's GPU nodes
are in maintenance (`drain`), and the existing SmolVLA eval has a pre-existing
camera-feature naming mismatch to resolve first. See `docs/vla_integration.md`.

## Moving to Real Hardware

Everything above is verified in this sandbox with `MockRobot` and, where
applicable, a fake LLM client - except the Gemini planner, which has also been
exercised live. Three things are built but genuinely **unverified** because
the hardware/services don't exist in this environment - this is what's left
before Week 4 is fully done in reality, not just in code:

| Component | What's verified here | What you need to do |
|---|---|---|
| **Gemini planner** | ✅ Verified live (function calling, multi-step tasks, re-planning after a denial) | `pip install -e ".[gemini]"`, set `GEMINI_API_KEY` in `.env`, run `python examples/gemini_loop.py`. Free-tier eligibility and model names change over time - e.g. `gemini-2.5-flash` returned 404 "no longer available to new users" in testing - so if a call 404s, pass `model=` to `GeminiPlanner`. Worked in testing: `gemini-3.1-flash-lite` (default, ~1s/call), `gemini-3.6-flash` (~2.4s/call). |
| **Anthropic planner** | Tool-use protocol logic, against a fake client only | `pip install -e ".[llm]"`, set `ANTHROPIC_API_KEY`, run `python examples/llm_loop.py`. `par doctor` will show `LLM Planner (Anthropic) ✓` once the key is set. |
| **ROS 2 adapter** | JSON message-mapping functions only | Install ROS 2 Jazzy or Humble, source its `setup.bash`. `par doctor` will show `ROS 2 ✓` once `rclpy` is importable. Then point `ROS2Robot`'s topic names at your robot's actual state/detection/command topics (real or simulated via Gazebo/Isaac Sim - same adapter serves both, per the spec's sim-to-real portability goal). Note: this machine has no official ROS 2 macOS/arm64 build and very little free disk, which is why `WebotsRobot` (below) exists as a non-ROS-2 interim path to a real simulated robot. |
| **Webots bridge** | `WebotsRobot`/`WebotsBridge` dispatch logic, against a fake bridge | Install Webots (manual download - Homebrew's cask is Gatekeeper-disabled). Follow `Reach/webots/README.md` to launch `par_arena.wbt` and its extern controller, then run `python examples/webots_loop.py`. |
| **Camera** | `CameraSource` interface + `MockCamera` | `pip install -e ".[camera]"`, attach a USB camera, use `USBCamera(device_index=...)`. `par doctor` will show `Camera ✓` (package-installed) once opencv is present; actual hardware capture still needs to be checked manually - a static check can't confirm a camera is physically attached and pointed at the workspace. |

Once all three are in place, the same `Agent`/`Skill`/`SafetyKernel` code runs
unchanged - swap the pieces `par demo` uses:

```python
from par.core.llm_planner import LLMPlanner
from par.robots.ros2_adapter import ROS2Robot
from par.safety.environment import load_profile

agent = Agent(registry, planner=LLMPlanner.from_api_key())
robot = ROS2Robot(state_topic="/your_robot/state", command_topic="/your_robot/cmd")
safety = SafetyKernel(load_profile("real_robot"))  # tighter limits than simulation
runtime = Runtime(agent, robot, safety_kernel=safety)
```

That is the whole migration: no other code changes, matching the spec's core
architectural principle that everything above the hardware adapter stays
hardware-independent.
