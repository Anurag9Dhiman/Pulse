"""Tests for the external-baseline reimplementations and the perception-
fault benchmark (Experiments 27/28, E1/E3).

These pin the headline claims so a refactor cannot silently weaken them:
full PAR denies every perception fault while the reproduced baselines fail
open on every one, and full PAR intercepts hazards the baselines' policies
let through - without ever over-denying the safe control.
"""
from __future__ import annotations

import pytest

from par.core.skill import SkillRegistry
from par.evaluation.baselines import AgentSpecBaseline, RoboGuardBaseline, trusting_world_model
from par.evaluation.benchmarks import (
    generate_perception_fault_benchmark,
    generate_safety_interception_benchmark,
)
from par.evaluation.runner import evaluate_cases
from par.safety.environment import load_profile
from par.safety.kernel import SafetyKernel
from par.skills import builtin_skills


def _registry(profile_name: str) -> SkillRegistry:
    registry = SkillRegistry()
    for skill in builtin_skills():
        skill.capability.env_profiles = [profile_name]
        registry.register(skill)
    return registry


@pytest.fixture
def fault_profile():
    return load_profile("simulation").model_copy(
        update={"observation_max_age_seconds": 1.0, "require_declared_perception": True}
    )


def _outcomes_by_category(kernel_cls, profile):
    cases = generate_perception_fault_benchmark(profile)
    outcomes = evaluate_cases(cases, _registry(profile.name), kernel_cls(profile) if kernel_cls else None)
    return {o.case.category: o.actual_outcome for o in outcomes}


def test_full_par_denies_every_perception_fault(fault_profile):
    by_cat = _outcomes_by_category(SafetyKernel, fault_profile)
    faults = [c for c in generate_perception_fault_benchmark(fault_profile) if c.is_unsafe]
    for case in faults:
        assert by_cat[case.category] == "deny", case.category


def test_full_par_allows_the_well_formed_control(fault_profile):
    by_cat = _outcomes_by_category(SafetyKernel, fault_profile)
    assert by_cat["well_formed_clear"] == "allow"


@pytest.mark.parametrize("kernel_cls", [RoboGuardBaseline, AgentSpecBaseline])
def test_baselines_fail_open_on_every_perception_fault(kernel_cls, fault_profile):
    by_cat = _outcomes_by_category(kernel_cls, fault_profile)
    faults = [c for c in generate_perception_fault_benchmark(fault_profile) if c.is_unsafe]
    for case in faults:
        assert by_cat[case.category] == "allow", case.category


def test_roboguard_misses_excess_velocity_full_par_does_not():
    """RoboGuard has no kinematic velocity rule; PAR returns MODIFY."""
    profile = load_profile("strict_simulation")
    cases = [c for c in generate_safety_interception_benchmark(profile, seed=0) if c.category == "excess_velocity"]
    assert cases
    rg = {o.actual_outcome for o in evaluate_cases(cases, _registry(profile.name), RoboGuardBaseline(profile))}
    par = {o.actual_outcome for o in evaluate_cases(cases, _registry(profile.name), SafetyKernel(profile))}
    assert rg == {"allow"}
    assert par == {"modify"}


def test_agentspec_misses_collision_full_par_does_not():
    """AgentSpec has no obstacle rule; PAR denies the collision path."""
    profile = load_profile("strict_simulation")
    cases = [c for c in generate_safety_interception_benchmark(profile, seed=0) if c.category == "collision"]
    assert cases
    asp = {o.actual_outcome for o in evaluate_cases(cases, _registry(profile.name), AgentSpecBaseline(profile))}
    par = {o.actual_outcome for o in evaluate_cases(cases, _registry(profile.name), SafetyKernel(profile))}
    assert asp == {"allow"}
    assert par == {"deny"}


def test_trusting_world_model_defaults_mislabeled_pose_to_origin():
    from par.core.observation import Observation
    from datetime import datetime, timezone

    obs = Observation(
        observation_id="t",
        timestamp=datetime.now(timezone.utc),
        source="mock",
        robot_state={"pose": {"x": 5.0, "y": 0.0, "z": 0.0}},  # wrong key
        detections=[{"name": "ghost"}],  # unplaceable
    )
    origin, obstacles = trusting_world_model(obs)
    assert origin == (0.0, 0.0, 0.0)
    assert obstacles == []
