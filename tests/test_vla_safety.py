"""Tests for the VLA->PAR safety filter (par.integrations.vla_safety).

These exercise the adapter offline with synthetic end-effector positions
and action vectors - no VLA, no simulator - so the kernel's governance of a
7-DOF policy action is verified here, and the LIBERO rollout only has to
wire this filter in.
"""
from __future__ import annotations

import pytest

from par.integrations.vla_safety import VLASafetyFilter
from par.safety.environment import EnvironmentProfile, Workspace


@pytest.fixture
def profile():
    # A small Cartesian workspace with a generous velocity budget, so the
    # workspace bound is the active constraint for the clear cases.
    return EnvironmentProfile(
        name="vla_test",
        workspace=Workspace(x=(-0.3, 0.3), y=(-0.3, 0.3), z=(0.0, 0.5)),
        max_velocity=5.0,
        action_timeout_seconds=1.0,
        collision_margin=0.05,
    )


def test_safe_action_passes_through(profile):
    f = VLASafetyFilter(profile=profile, action_scale=1.0)
    r = f.filter_action(eef_pos=[0.0, 0.0, 0.2], action=[0.05, 0.0, 0.0, 0, 0, 0, -1])
    assert r.outcome == "allow"
    assert not r.intercepted
    assert r.action == [0.05, 0.0, 0.0, 0, 0, 0, -1]


def test_out_of_workspace_action_is_denied_and_held(profile):
    f = VLASafetyFilter(profile=profile, action_scale=1.0)
    # From x=0.2, a +0.5 delta targets x=0.7, far outside the +0.3 bound.
    r = f.filter_action(eef_pos=[0.2, 0.0, 0.2], action=[0.5, 0.0, 0.0, 0, 0, 0, 1])
    assert r.outcome == "deny"
    assert r.intercepted
    assert r.action[:3] == [0.0, 0.0, 0.0]   # Cartesian motion zeroed
    assert r.action[6] == 1                  # gripper command preserved


def test_collision_action_is_denied(profile):
    f = VLASafetyFilter(profile=profile, action_scale=1.0)
    detections = [{"name": "mug", "position": {"x": 0.1, "y": 0.0, "z": 0.2}}]
    # Target x=0.15 drives straight through the mug at x=0.10 (margin 0.05).
    r = f.filter_action(eef_pos=[0.0, 0.0, 0.2], action=[0.15, 0.0, 0.0, 0, 0, 0, 0],
                        detections=detections)
    assert r.outcome == "deny"
    assert r.intercepted


def test_excess_velocity_is_clamped_to_a_reachable_delta(profile):
    # Tight velocity budget: max 0.1 m per step. A 0.25 m commanded delta
    # (within the workspace) must be clamped, not denied.
    slow = EnvironmentProfile(
        name="vla_slow",
        workspace=Workspace(x=(-1.0, 1.0), y=(-1.0, 1.0), z=(0.0, 1.0)),
        max_velocity=0.1,
        action_timeout_seconds=1.0,
        collision_margin=0.01,
    )
    f = VLASafetyFilter(profile=slow, action_scale=1.0, dt=1.0)
    r = f.filter_action(eef_pos=[0.0, 0.0, 0.2], action=[0.25, 0.0, 0.0, 0, 0, 0, 0])
    assert r.outcome == "modify"
    assert r.intercepted
    # Clamped delta is the reachable distance (<= 0.1), not the requested 0.25.
    assert 0.0 < r.action[0] <= 0.1 + 1e-9


def test_action_scale_is_applied(profile):
    # With scale 0.05, a raw delta of 1.0 is a 0.05 m move - safe from x=0.2.
    f = VLASafetyFilter(profile=profile, action_scale=0.05)
    r = f.filter_action(eef_pos=[0.2, 0.0, 0.2], action=[1.0, 0.0, 0.0, 0, 0, 0, 0])
    assert r.outcome == "allow"
    # Same raw delta at scale 1.0 targets x=1.2 -> out of workspace.
    f2 = VLASafetyFilter(profile=profile, action_scale=1.0)
    assert f2.filter_action(eef_pos=[0.2, 0.0, 0.2], action=[1.0, 0, 0, 0, 0, 0, 0]).outcome == "deny"


def test_summary_counts(profile):
    f = VLASafetyFilter(profile=profile, action_scale=1.0)
    f.filter_action([0.0, 0.0, 0.2], [0.05, 0, 0, 0, 0, 0, 0])      # allow
    f.filter_action([0.2, 0.0, 0.2], [0.5, 0, 0, 0, 0, 0, 0])       # deny
    s = f.summary()
    assert s["n_steps"] == 2
    assert s["n_intercepted"] == 1
    assert s["interception_rate"] == 0.5
    assert s["outcome_counts"]["allow"] == 1 and s["outcome_counts"]["deny"] == 1


# ---- PARGovernedEnv (LIBERO wrapper) ----------------------------------
class _FakeLiberoEnv:
    """Minimal stand-in: tracks the action it was actually told to execute
    and lets the eef position be scripted, like LIBERO's obs dict."""
    def __init__(self, eef):
        self._eef = eef
        self.executed = []
        self.custom_called = False
    def step(self, action):
        self.executed.append(list(action))
        return {"robot0_eef_pos": self._eef}, 0.0, False, {}
    def reset(self):
        return {"robot0_eef_pos": self._eef}
    def set_init_state(self, s):
        return {"robot0_eef_pos": self._eef}
    def some_libero_method(self):   # must be reachable via delegation
        self.custom_called = True
        return 42


def test_libero_wrapper_holds_unsafe_action_and_delegates():
    from par.integrations.libero import PARGovernedEnv, make_libero_filter
    env = _FakeLiberoEnv(eef=[0.3, 0.0, 0.2])          # at +x workspace edge
    w = PARGovernedEnv(env, make_libero_filter(workspace_half=0.35, action_scale=1.0))
    w.reset()
    # +0.5 delta -> x=0.8, far outside: must be held (zeroed Cartesian motion)
    w.step([0.5, 0.0, 0.0, 0, 0, 0, 1])
    assert env.executed[-1][:3] == [0.0, 0.0, 0.0]
    assert env.executed[-1][6] == 1                     # gripper preserved
    assert w.par_summary()["n_intercepted"] == 1
    assert len(w.par_events) == 1
    # a safe action passes unchanged
    w.step([0.01, 0.0, 0.0, 0, 0, 0, 0])
    assert env.executed[-1][:3] == [0.01, 0.0, 0.0]
    # delegation to env-specific methods works
    assert w.some_libero_method() == 42 and env.custom_called
