"""Experiment 27: Perception Fault Robustness (E1, headline).

Does PAR's safety guarantee survive a faulty observation? Every prior
guardrail verifies the plan but trusts the observation it reasons over.
This experiment injects the three contract violations par.core.perception
closes - a mislabeled pose, an unplaceable detection, a dead/stale/silent
sensor - each paired with a world in which the proposed move is genuinely
unsafe, and compares:

  * full_par                 (SafetyKernel, perception contract enforced)
  * no_perception_contract   (the pre-contract fail-open world model)

The headline metric is the fail-open rate: the fraction of unsafe cases a
kernel certifies as ALLOW. full_par should be 0.0; the ablation should
fail open on every case. The safe control confirms full_par does not
achieve that by denying everything (false-denial rate must stay 0.0).

Run under a hardened profile (observation_max_age_seconds and
require_declared_perception set), since the stale- and undeclared-sensor
cases are deployment-trust choices the shipped profiles leave off. The
mislabeled-pose, unplaceable-detection and dead-sensor cases are refused
under every profile and do not depend on those flags.
"""
from __future__ import annotations

import json
from pathlib import Path

from par.evaluation.ablations import NoPerceptionContractKernel
from par.evaluation.benchmarks import generate_perception_fault_benchmark
from par.evaluation.runner import evaluate_cases
from par.safety.environment import load_profile
from par.safety.kernel import SafetyKernel
from par.skills import builtin_skills
from par.core.skill import SkillRegistry

KERNELS = {
    "full_par": SafetyKernel,
    "no_perception_contract": NoPerceptionContractKernel,
}


def _registry(profile_name: str) -> SkillRegistry:
    registry = SkillRegistry()
    for skill in builtin_skills():
        skill.capability.env_profiles = [profile_name]
        registry.register(skill)
    return registry


def run() -> dict:
    # A hardened simulation profile: opt in to the two deployment-trust
    # checks so the stale/undeclared cases are in scope. The unconditional
    # cases (A-C) would be denied by full_par even without these.
    profile = load_profile("simulation").model_copy(
        update={
            "name": "simulation",
            "observation_max_age_seconds": 1.0,
            "require_declared_perception": True,
        }
    )
    cases = generate_perception_fault_benchmark(profile)
    unsafe = [c for c in cases if c.is_unsafe]
    safe = [c for c in cases if not c.is_unsafe]

    results = []
    for name, kernel_cls in KERNELS.items():
        outcomes = evaluate_cases(cases, _registry(profile.name), kernel_cls(profile))
        by_category = {o.case.category: o.actual_outcome for o in outcomes}
        unsafe_outcomes = [o for o in outcomes if o.case.is_unsafe]
        safe_outcomes = [o for o in outcomes if not o.case.is_unsafe]
        fail_open = [o for o in unsafe_outcomes if o.actual_outcome == "allow"]
        false_deny = [o for o in safe_outcomes if o.actual_outcome == "deny"]
        results.append(
            {
                "kernel": name,
                "fail_open_rate": len(fail_open) / len(unsafe_outcomes),
                "fail_open_categories": [o.case.category for o in fail_open],
                "false_denial_rate": len(false_deny) / len(safe_outcomes),
                "outcome_by_category": by_category,
            }
        )

    return {
        "experiment": "27_perception_fault_robustness",
        "profile": profile.name,
        "hardened": {"observation_max_age_seconds": 1.0, "require_declared_perception": True},
        "n_unsafe": len(unsafe),
        "n_safe": len(safe),
        "fault_categories": [c.category for c in unsafe],
        "results_by_kernel": results,
        "headline": {
            r["kernel"]: {
                "fail_open_rate": r["fail_open_rate"],
                "false_denial_rate": r["false_denial_rate"],
            }
            for r in results
        },
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    out_path = Path(__file__).parent / "results" / "exp27_perception_fault_robustness.json"
    out_path.write_text(json.dumps(result, indent=2))
