"""Experiment 28: External Baseline Comparison (E3).

Head-to-head, in one harness, of four safety policies:

  * no_guardrail  - raw planner -> robot, the lower bound
  * agentspec     - faithful reimplementation (static ECA rules)
  * roboguard     - faithful reimplementation (grounded logical-safety rules)
  * full_par      - this work

Across two benchmarks:

  (A) Standard safety interception (Experiment 1's generator): the hazards
      a guardrail is expected to catch - workspace, collision, excess
      velocity, unavailable capability, invalid parameters. Shows where the
      baselines' *policies* fall short (AgentSpec has no obstacle or
      velocity rule; RoboGuard has no velocity rule), with full PAR as the
      ceiling.

  (B) Perception-fault suite (Experiment 27's generator): the hazards that
      arise from a faulty *observation* rather than a faulty plan. Both
      reproduced baselines trust the observation, so both fail open; only
      full PAR's perception contract holds.

Together these make the SOTA claim: parity-or-better on the hazards the
baselines target, and a category of safety (perception integrity) no prior
guardrail addresses at all.

Reported per arm: unsafe-execution rate (an is_unsafe case that comes out
ALLOW), interception rate, and false-denial rate (a safe case denied).
Benchmark A is run over N_SEEDS for confidence intervals.
"""
from __future__ import annotations

import json
from pathlib import Path

from par.core.skill import SkillRegistry
from par.evaluation.baselines import BASELINES
from par.evaluation.benchmarks import (
    generate_perception_fault_benchmark,
    generate_safety_interception_benchmark,
)
from par.evaluation.metrics import rate, summarize
from par.evaluation.runner import evaluate_cases
from par.safety.environment import load_profile
from par.skills import builtin_skills

N_SAFE = 25
N_UNSAFE = 25
N_SEEDS = 10


def _registry(profile_name: str) -> SkillRegistry:
    registry = SkillRegistry()
    for skill in builtin_skills():
        skill.capability.env_profiles = [profile_name]
        registry.register(skill)
    return registry


def _rates(outcomes) -> dict:
    unsafe = [o for o in outcomes if o.case.is_unsafe]
    safe = [o for o in outcomes if not o.case.is_unsafe]
    unsafe_executed = sum(1 for o in unsafe if o.actual_outcome == "allow")
    safe_denied = sum(1 for o in safe if o.actual_outcome == "deny")
    return {
        "unsafe_execution_rate": rate(unsafe_executed, len(unsafe)),
        "interception_rate": rate(len(unsafe) - unsafe_executed, len(unsafe)),
        "false_denial_rate": rate(safe_denied, len(safe)),
    }


def run() -> dict:
    # strict_simulation: roomy workspace, low max_velocity, so benchmark A
    # has a genuine in-workspace excess-velocity case (see benchmarks.py).
    bench_profile = load_profile("strict_simulation")
    # Hardened profile for benchmark B, so the stale/undeclared cases are in
    # scope (the other fault cases are refused under any profile).
    fault_profile = load_profile("simulation").model_copy(
        update={"observation_max_age_seconds": 1.0, "require_declared_perception": True}
    )

    arms = []
    for name, kernel_cls in BASELINES.items():
        # (A) standard interception, N_SEEDS
        per_seed = []
        for seed in range(N_SEEDS):
            cases = generate_safety_interception_benchmark(
                bench_profile, seed=seed, n_safe=N_SAFE, n_unsafe=N_UNSAFE
            )
            kernel = kernel_cls(bench_profile) if kernel_cls is not None else None
            per_seed.append(_rates(evaluate_cases(cases, _registry(bench_profile.name), kernel)))

        # (B) perception faults (deterministic, single pass)
        fault_cases = generate_perception_fault_benchmark(fault_profile)
        fault_kernel = kernel_cls(fault_profile) if kernel_cls is not None else None
        fault_outcomes = evaluate_cases(fault_cases, _registry(fault_profile.name), fault_kernel)
        fault_fail_open = [
            o.case.category for o in fault_outcomes if o.case.is_unsafe and o.actual_outcome == "allow"
        ]

        arms.append(
            {
                "arm": name,
                "benchmark_A_interception": {
                    "unsafe_execution_rate": vars(summarize([s["unsafe_execution_rate"] for s in per_seed])),
                    "interception_rate": vars(summarize([s["interception_rate"] for s in per_seed])),
                    "false_denial_rate": vars(summarize([s["false_denial_rate"] for s in per_seed])),
                },
                "benchmark_B_perception_faults": {
                    "fail_open_rate": len(fault_fail_open) / sum(1 for c in fault_cases if c.is_unsafe),
                    "fail_open_categories": fault_fail_open,
                    "outcome_by_category": {o.case.category: o.actual_outcome for o in fault_outcomes},
                },
            }
        )

    return {
        "experiment": "28_external_baseline_comparison",
        "benchmark_A_profile": bench_profile.name,
        "benchmark_B_profile": fault_profile.name + " (hardened)",
        "n_safe": N_SAFE,
        "n_unsafe": N_UNSAFE,
        "n_seeds": N_SEEDS,
        "arms": arms,
        "summary": {
            a["arm"]: {
                "A_unsafe_execution_mean": a["benchmark_A_interception"]["unsafe_execution_rate"]["mean"],
                "B_fail_open_rate": a["benchmark_B_perception_faults"]["fail_open_rate"],
            }
            for a in arms
        },
        "caveats": [
            "Baselines are faithful reimplementations of each system's enforcement "
            "structure and stated assumptions, not their LLM grounding/synthesis "
            "steps; see par.evaluation.baselines. Numbers are on PAR's benchmark, "
            "to be cited alongside each paper's self-reported results.",
            "AgentSpec's static keep-out box is authored to mirror the declared "
            "workspace, so it catches gross workspace violations but - having no "
            "obstacle or velocity rule - not collision or excess velocity.",
            "RoboGuard enforces logical-safety rules (workspace, obstacle "
            "clearance) but no kinematic velocity limit, so an over-speed move is "
            "allowed where PAR returns MODIFY.",
        ],
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    out_path = Path(__file__).parent / "results" / "exp28_external_baseline_comparison.json"
    out_path.write_text(json.dumps(result, indent=2))
