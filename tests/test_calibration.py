"""Calibration turns the envelope into a measurement, so these tests are
mostly about the two properties that make a measured bound trustworthy:
it must resist a poisoned sample, and it must never widen itself."""
from __future__ import annotations

import math

import pytest

from par.safety.calibration import (
    CalibrationError,
    EnvelopeCalibrator,
    _quantile,
)
from par.safety.environment import EnvironmentProfile, Workspace


def _box_samples(n=1000, lo=0.0, hi=1.0):
    """n poses spread evenly through the cube [lo, hi]^3."""
    return [
        (lo + (hi - lo) * i / (n - 1),) * 3
        for i in range(n)
    ]


def _calibrator(samples, speeds=None):
    calibrator = EnvelopeCalibrator()
    calibrator.observe_many(samples, speeds)
    return calibrator


# ----------------------------------------------------------- the quantile


def test_quantile_interpolates_between_samples():
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert _quantile(values, 0.0) == 0.0
    assert _quantile(values, 1.0) == 4.0
    assert _quantile(values, 0.5) == 2.0
    assert _quantile(values, 0.25) == 1.0


def test_quantile_of_empty_is_an_error():
    with pytest.raises(CalibrationError):
        _quantile([], 0.5)


# ------------------------------------------------------------- collecting


def test_non_finite_samples_are_dropped_not_counted():
    calibrator = EnvelopeCalibrator()
    calibrator.observe((0.0, 0.0, 0.0))
    calibrator.observe((float("nan"), 0.0, 0.0))
    calibrator.observe((0.0, float("inf"), 0.0))
    assert calibrator.n_samples == 1


def test_summary_refuses_too_few_samples():
    calibrator = _calibrator(_box_samples(n=10))
    with pytest.raises(CalibrationError, match="only 10 samples"):
        calibrator.summary()


# -------------------------------------------------------- the envelope


def test_envelope_brackets_the_observed_motion():
    summary = _calibrator(_box_samples(lo=0.2, hi=0.8)).summary(margin=0.05)
    for bounds in (summary.workspace.x, summary.workspace.y, summary.workspace.z):
        assert bounds[0] < 0.2
        assert bounds[1] > 0.8


def test_margin_adds_headroom_on_both_sides():
    tight = _calibrator(_box_samples()).summary(margin=0.0)
    loose = _calibrator(_box_samples()).summary(margin=0.25)
    assert loose.workspace.z[0] == pytest.approx(tight.workspace.z[0] - 0.25)
    assert loose.workspace.z[1] == pytest.approx(tight.workspace.z[1] + 0.25)


def test_coverage_reports_the_fraction_actually_admitted():
    summary = _calibrator(_box_samples()).summary(quantile=1.0, margin=0.0)
    assert summary.coverage == pytest.approx(1.0)


def test_a_single_teleported_sample_barely_moves_a_quantile_envelope():
    """The property that justifies quantiles over min/max: one poisoned
    frame must not widen the permitted world."""
    clean = _box_samples(n=1000, lo=0.0, hi=1.0)
    poisoned = clean + [(500.0, 500.0, 500.0)]

    honest = _calibrator(clean).summary(quantile=0.99, margin=0.0)
    attacked = _calibrator(poisoned).summary(quantile=0.99, margin=0.0)

    # The raw extreme moved by 499m; the envelope must not follow it.
    assert attacked.observed_max[2] == 500.0
    assert attacked.workspace.z[1] < honest.workspace.z[1] + 0.05


def test_speed_ceiling_comes_from_the_speed_quantile():
    samples = _box_samples(n=500)
    speeds = [0.5] * 500
    summary = _calibrator(samples, speeds).summary(speed_margin=1.0)
    assert summary.max_velocity == pytest.approx(0.5)
    assert summary.observed_speed_max == pytest.approx(0.5)


def test_no_speed_samples_yields_no_speed_claim():
    summary = _calibrator(_box_samples()).summary()
    assert summary.max_velocity == 0.0


# ------------------------------------------- calibration may only shrink


def test_operator_limit_clips_a_wider_calibration():
    hard = Workspace(x=(0.0, 0.5), y=(0.0, 0.5), z=(0.0, 0.5))
    summary = _calibrator(_box_samples(lo=0.0, hi=1.0)).summary(
        margin=0.0, within=hard
    )
    assert summary.workspace.x[1] <= 0.5
    assert summary.clipped_by_limit is True


def test_calibration_never_widens_the_operator_limit():
    """An adversary controlling the whole warmup rollout may make the robot
    less free than the operator allowed, never freer."""
    hard = Workspace(x=(-1.0, 1.0), y=(-1.0, 1.0), z=(-1.0, 1.0))
    # Every sample sits far outside the limit, on purpose.
    samples = [(5.0, 5.0, 5.0)] * 200 + [(0.5, 0.5, 0.5)] * 200
    summary = _calibrator(samples).summary(margin=10.0, within=hard)
    for bounds, limit in (
        (summary.workspace.x, hard.x),
        (summary.workspace.y, hard.y),
        (summary.workspace.z, hard.z),
    ):
        assert bounds[0] >= limit[0]
        assert bounds[1] <= limit[1]


def test_motion_entirely_outside_the_limit_is_an_error_not_an_empty_box():
    hard = Workspace(x=(0.0, 1.0), y=(0.0, 1.0), z=(0.0, 1.0))
    samples = [(5.0, 5.0, 5.0)] * 200
    with pytest.raises(CalibrationError, match="entirely outside"):
        _calibrator(samples).summary(margin=0.0, within=hard)


# ------------------------------------------------------------ the profile


def _profile(**kwargs):
    defaults = dict(
        name="test",
        workspace=Workspace(x=(-1.0, 1.0), y=(-1.0, 1.0), z=(-1.0, 1.0)),
        max_velocity=1.0,
        action_timeout_seconds=1.0,
    )
    defaults.update(kwargs)
    return EnvironmentProfile(**defaults)


def test_calibrate_tightens_a_declared_profile():
    profile = _profile()
    tightened = _calibrator(
        _box_samples(n=500, lo=0.0, hi=0.4), [0.2] * 500
    ).calibrate(profile, margin=0.01, speed_margin=1.0)

    assert tightened.workspace.z[1] < profile.workspace.z[1]
    assert tightened.max_velocity == pytest.approx(0.2)
    # untouched fields survive
    assert tightened.name == profile.name
    assert tightened.action_timeout_seconds == profile.action_timeout_seconds


def test_calibrate_treats_the_declared_workspace_as_a_hard_limit():
    profile = _profile(workspace=Workspace(x=(0.0, 0.3), y=(0.0, 0.3), z=(0.0, 0.3)))
    tightened = _calibrator(_box_samples(n=500, lo=0.0, hi=1.0)).calibrate(
        profile, margin=0.0
    )
    assert tightened.workspace.x[1] <= 0.3


def test_calibrate_never_raises_the_declared_speed_ceiling():
    profile = _profile(max_velocity=0.25)
    tightened = _calibrator(_box_samples(n=500), [9.0] * 500).calibrate(
        profile, margin=0.0
    )
    assert tightened.max_velocity == pytest.approx(0.25)


def test_calibrated_profile_is_usable_by_the_kernel():
    """The point of the module: what it emits must drop straight into the
    kernel with no further editing."""
    from par.core.action import Action
    from par.core.capability import Capability, RiskLevel
    from par.core.observation import Observation
    from par.safety.kernel import SafetyKernel
    from par.safety.policy import PolicyOutcome
    from datetime import datetime, timezone

    profile = _profile()
    tightened = _calibrator(
        _box_samples(n=500, lo=0.0, hi=0.4), [0.2] * 500
    ).calibrate(profile, margin=0.01, speed_margin=1.0)
    kernel = SafetyKernel(profile=tightened)

    observation = Observation(
        observation_id="o1",
        timestamp=datetime.now(timezone.utc),
        source="test",
        robot_state={"position": {"x": 0.1, "y": 0.1, "z": 0.1}},
        detections=[],
    )
    capability = Capability(
        name="move", description="", risk=RiskLevel.LOW, env_profiles=["test"]
    )

    def move(target):
        return Action(
            action_id="a1",
            skill_name="move",
            parameters=target,
            created_at=datetime.now(timezone.utc),
        )

    inside = kernel.check(move({"x": 0.2, "y": 0.2, "z": 0.2}), observation, capability)
    assert inside.outcome in (PolicyOutcome.ALLOW, PolicyOutcome.MODIFY)

    outside = kernel.check(move({"x": 0.9, "y": 0.9, "z": 0.9}), observation, capability)
    assert outside.outcome is PolicyOutcome.DENY
