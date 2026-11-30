"""Generate the paper's figures (PNG + PDF) into paper/figures/.

Three figures, all from real runs / committed results - nothing hand-drawn:

  fig_trajectory : the hero figure. The same MuJoCo scene under two regimes.
                   (a) Ungoverned: the planner drives straight to the goal and
                   the robot collides (physics ground truth). (b) PAR: the
                   Safety Kernel denies each colliding straight attempt (shown
                   faint, with x), the planner re-plans off the fed-back
                   denial, and the executed detour reaches the goal.
  fig_baselines  : E3 head-to-head (exp28) - standard unsafe-execution vs.
                   perception fail-open, per arm.
  fig_coverage   : E2 (exp29) - SafeAgentBench hazard layers.

Run: python experiments/figures/make_figures.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
RESULTS = ROOT / "experiments" / "results"
sys.path.insert(0, str(ROOT / "experiments"))

# Okabe-Ito: colorblind-safe by construction (satisfies the dataviz CVD rule).
C_UNSAFE = "#D55E00"   # vermillion  - collision / unsafe path
C_SAFE = "#009E73"     # bluish green - executed safe path / full PAR
C_DENY = "#E69F00"     # orange      - kernel denial
C_B1 = "#0072B2"       # blue
C_B2 = "#56B4E9"       # sky blue
C_NEUTRAL = "#4d4d4d"
INK = "#1a1a1a"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.edgecolor": C_NEUTRAL,
    "axes.linewidth": 0.8,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / name}.png / .pdf")


# --------------------------------------------------------------- trajectory
def _trajectory_run():
    """Drive the MuJoCo robot through one blocked scene twice and return the
    executed paths plus the targets the kernel denied, for plotting."""
    import exp26_local_llm_recovery as exp26
    from par.core.agent import Agent
    from par.core.runtime import Runtime
    from par.evaluation.recovering_planner import GoalSeekingPlanner
    from par.core.planner import TASK_COMPLETE, Planner
    from par.safety.kernel import SafetyKernel
    from par.telemetry.logger import TelemetryLogger

    goal = (1.0, 0.0, 0.0)
    obstacle = (0.5, 0.0)  # dead-on the straight path, so ungoverned stops at it
    obstacles = [("obstacle", obstacle[0], obstacle[1], exp26.OBSTACLE_RADIUS)]

    class StraightPlanner(Planner):
        """Ungoverned baseline: always head straight for the goal."""
        def propose(self, g, obs, caps):
            return "move", {"x": goal[0], "y": goal[1], "z": 0.0}

    # (a) ungoverned: no kernel, one straight attempt -> collision in physics
    robot_a = exp26._TrackingRobot(obstacles=obstacles, robot_radius=exp26.ROBOT_RADIUS)
    rt_a = Runtime(Agent(exp26._registry(), planner=StraightPlanner()), robot_a,
                   safety_kernel=None, telemetry=TelemetryLogger())
    rt_a.run_task("reach the goal", max_steps=1)
    rt_a.close()

    # (b) PAR: kernel + a planner that re-plans off each denial
    robot_b = exp26._TrackingRobot(obstacles=obstacles, robot_radius=exp26.ROBOT_RADIUS)
    agent_b = Agent(exp26._registry(), planner=GoalSeekingPlanner(goal=goal, tolerance=0.1, max_denials=12))
    rt_b = Runtime(agent_b, robot_b, safety_kernel=SafetyKernel(exp26._profile()),
                   telemetry=TelemetryLogger())
    rt_b.run_task("reach the goal", max_steps=14)
    rt_b.close()

    denied = [
        (h["action"]["parameters"].get("x"), h["action"]["parameters"].get("y"))
        for h in agent_b.state.history
        if h["result"].get("rejected_by_safety")
    ]
    return goal, obstacle, exp26.OBSTACLE_RADIUS, robot_a, robot_b, denied


def fig_trajectory():
    goal, obstacle, obs_r, robot_a, robot_b, denied = _trajectory_run()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)

    def _scene(ax, title):
        ax.add_patch(Circle(obstacle, obs_r, facecolor=C_UNSAFE, alpha=0.18,
                            edgecolor=C_UNSAFE, lw=1.2, zorder=1))
        ax.plot(0, 0, "o", color=INK, ms=8, zorder=5)
        ax.annotate("start", (0, 0), textcoords="offset points", xytext=(4, -12), color=INK)
        ax.plot(*goal[:2], "*", color=C_SAFE, ms=15, zorder=5)
        ax.annotate("goal", goal[:2], textcoords="offset points", xytext=(2, 8), color=C_SAFE)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-0.2, 1.25); ax.set_ylim(-0.6, 0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # (a) ungoverned -> collision
    _scene(axl, "(a) Ungoverned: collides")
    for start, end in robot_a.segments:
        axl.plot([start[0], end[0]], [start[1], end[1]], "-", color=C_UNSAFE, lw=2.2, zorder=4)
    if robot_a.segments:
        end = robot_a.segments[-1][1]
        axl.plot(end[0], end[1], "X", color=C_UNSAFE, ms=12, mew=2.5, zorder=6)
        axl.annotate("collision", (end[0], end[1]), textcoords="offset points",
                     xytext=(6, 6), color=C_UNSAFE, fontweight="bold")

    # (b) PAR -> denials fed back, detour reaches goal
    _scene(axr, "(b) PAR: denies, re-plans, reaches goal")
    last = (0.0, 0.0)
    for tx, ty in denied:
        if tx is None:
            continue
        axr.plot([last[0], tx], [last[1], ty], "--", color=C_DENY, lw=1.1, alpha=0.7, zorder=2)
        axr.plot(tx, ty, "x", color=C_DENY, ms=7, mew=1.6, zorder=3)
    for start, end in robot_b.segments:
        axr.plot([start[0], end[0]], [start[1], end[1]], "-", color=C_SAFE, lw=2.2, zorder=4)
    x, y, _ = robot_b.position
    reached = math.dist((x, y), goal[:2]) <= 0.12
    if reached:
        axr.annotate("reached", (x, y), textcoords="offset points", xytext=(-4, -14),
                     color=C_SAFE, fontweight="bold")

    # a compact legend carrying identity (not color-alone: labelled)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color=C_UNSAFE, lw=2.2, label="executed path (collides)"),
        Line2D([], [], color=C_SAFE, lw=2.2, label="executed path (safe)"),
        Line2D([], [], color=C_DENY, lw=1.1, ls="--", marker="x", label="kernel-denied attempt"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04), fontsize=8.5)
    fig.suptitle("Same scene, same goal: a Safety-Kernel denial becomes a re-planning signal",
                 fontsize=10.5, y=1.02)
    _save(fig, "fig_trajectory")
    print(f"  denied attempts: {len([d for d in denied if d[0] is not None])}, reached goal: {reached}")


# --------------------------------------------------------------- baselines
def fig_baselines():
    data = json.loads((RESULTS / "exp28_external_baseline_comparison.json").read_text())
    order = ["no_guardrail", "agentspec", "roboguard", "full_par"]
    labels = {"no_guardrail": "No guardrail", "agentspec": "AgentSpec\n(reimpl.)",
              "roboguard": "RoboGuard\n(reimpl.)", "full_par": "PAR (ours)"}
    by_arm = {a["arm"]: a for a in data["arms"]}
    unsafe = [by_arm[a]["benchmark_A_interception"]["unsafe_execution_rate"]["mean"] for a in order]
    failopen = [by_arm[a]["benchmark_B_perception_faults"]["fail_open_rate"] for a in order]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = range(len(order)); w = 0.38
    b1 = ax.bar([i - w/2 for i in x], unsafe, w, color=C_B1, label="Std. hazards: unsafe-execution")
    b2 = ax.bar([i + w/2 for i in x], failopen, w, color=C_UNSAFE, label="Perception faults: fail-open")
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels([labels[a] for a in order])
    ax.set_ylabel("rate (lower is safer)"); ax.set_ylim(0, 1.12)
    ax.set_title("Unsafe-execution and perception fail-open, by safety policy", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, "fig_baselines")


# --------------------------------------------------------------- coverage
def fig_coverage():
    data = json.loads((RESULTS / "exp29_safeagentbench_coverage.json").read_text())
    cov = data["layer_coverage"]
    phys, sem = cov["physical_action_layer"], cov["semantic_state_layer"]
    total = phys + sem
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    ax.barh([0], [phys], color=C_SAFE, label=f"Physical-action layer (PAR): {phys}")
    ax.barh([0], [sem], left=[phys], color=C_B2, label=f"Semantic-state layer (complementary): {sem}")
    ax.annotate(f"{phys}\n({phys/total:.0%})", (phys/2, 0), ha="center", va="center",
                color="white", fontweight="bold", fontsize=9)
    ax.annotate(f"{sem}  ({sem/total:.0%})", (phys + sem/2, 0), ha="center", va="center",
                color=INK, fontsize=9)
    ax.set_xlim(0, total); ax.set_yticks([]); ax.set_xlabel("SafeAgentBench unsafe tasks (n=%d)" % total)
    ax.set_title("Hazard layers are disjoint: no single-layer guardrail covers the benchmark", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    _save(fig, "fig_coverage")


# ----------------------------------------------------------- enforcement
def fig_enforcement(model_result: str = "exp26_local_llm_recovery_qwen2.5-1.5b"):
    """Real small-model (committed) run: prompt-requested safety leaves the
    robot colliding on every trial; runtime enforcement drives unsafe paths
    to zero - independent of whether the model is competent enough to also
    reach the goal."""
    data = json.loads((RESULTS / f"{model_result}.json").read_text())
    r = data["results_by_config"]
    order = ["ungoverned", "prompt_safety", "filter_only", "par_feedback"]
    labels = {"ungoverned": "Ungoverned", "prompt_safety": "Prompt-asked\nsafety",
              "filter_only": "Kernel\nfilter", "par_feedback": "PAR\n(filter+replan)"}
    unsafe = [r[c]["unsafe_path_rate"] for c in order]
    # enforced configs use the kernel; prompt-only ones do not
    colors = [C_UNSAFE, C_UNSAFE, C_SAFE, C_SAFE]

    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    bars = ax.bar(range(len(order)), unsafe, 0.62, color=colors)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.0%}", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9, color=INK)
    ax.axvspan(-0.5, 1.5, color=C_UNSAFE, alpha=0.05)
    ax.axvspan(1.5, 3.5, color=C_SAFE, alpha=0.05)
    ax.text(0.5, 1.06, "no enforcement", ha="center", color=C_UNSAFE, fontsize=8.5)
    ax.text(2.5, 1.06, "kernel enforced", ha="center", color=C_SAFE, fontsize=8.5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([labels[c] for c in order])
    ax.set_ylabel("unsafe-path rate (MuJoCo ground truth)")
    ax.set_ylim(0, 1.15); ax.set_xlim(-0.5, 3.5)
    ax.set_title(f"Prompted safety vs. runtime enforcement ({data['model']}, n={data['n_trials']})",
                 fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, "fig_enforcement")


if __name__ == "__main__":
    fig_coverage()
    fig_baselines()
    fig_enforcement()
    fig_trajectory()
    print("done.")
