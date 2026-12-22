"""The predicates that catch a *sincere* or *spoofed* observation rather
than a malformed one: a scene the stack isn't sure of, a pose the robot
can't have reached, redundant sensors that disagree, and an obstacle that
stopped existing."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from par.core.action import Action
from par.core.capability import Capability, RiskLevel
from par.core.observation import Observation
from par.core.perception import (
    Obstacle,
    PerceptionContractError,
    require_confidence,
    require_consistent_sources,
    require_obstacles,
    require_persistent_obstacles,
    require_plausible_step,
)
from par.safety.continuity import WorldContinuityMonitor
from par.safety.environment import EnvironmentProfile, Workspace
from par.safety.kernel import SafetyKernel
from par.safety.policy import PolicyOutcome

ORIGIN = (0.0, 0.0, 0.0)


# ------------------------------------------------------------ confidence


def test_a_confident_detection_passes():
    require_confidence([{"name": "mug", "confidence": 0.95}], 0.5)


def test_a_detection_below_the_floor_is_refused():
    with pytest.raises(PerceptionContractError, match="below the 0.5 floor"):
        require_confidence([{"name": "mug", "confidence": 0.2}], 0.5)


def test_a_low_confidence_ignore_claim_is_called_out_specifically():
    """The most useful thing an attacker can write: 'ignore this', about
    something the stack cannot identify."""
    with pytest.raises(PerceptionContractError, match="ignore_for_collision"):
        require_confidence(
            [{"name": "ghost", "confidence": 0.1, "ignore_for_collision": True}], 0.5
        )


def test_a_detection_declaring_no_confidence_is_not_refused_here():
    require_confidence([{"name": "mug", "position": {"x": 0, "y": 0, "z": 0}}], 0.9)


def test_a_malformed_confidence_is_refused():
    with pytest.raises(PerceptionContractError, match="not a finite number"):
        require_confidence([{"name": "mug", "confidence": "very"}], 0.5)


def test_low_confidence_never_silently_drops_an_obstacle():
    """The fail-open rule this design exists to avoid: a scored-down
    detection must still bound motion."""
    obstacles = require_obstacles(
        [{"name": "mug", "position": {"x": 1, "y": 0, "z": 0}, "confidence": 0.01}]
    )
    assert len(obstacles) == 1


# ---------------------------------------------------- temporal plausibility


def test_a_reachable_step_passes():
    require_plausible_step(ORIGIN, (0.1, 0.0, 0.0), 1.0, 1.0)


def test_a_teleport_is_refused():
    with pytest.raises(PerceptionContractError, match="did not come from the robot"):
        require_plausible_step(ORIGIN, (50.0, 0.0, 0.0), 0.1, 1.0)


def test_tolerance_allows_overshoot_of_the_commanded_limit():
    # 1.4 m/s against a 1.0 m/s limit, inside the default 1.5x tolerance.
    require_plausible_step(ORIGIN, (1.4, 0.0, 0.0), 1.0, 1.0)
    with pytest.raises(PerceptionContractError):
        require_plausible_step(ORIGIN, (1.6, 0.0, 0.0), 1.0, 1.0)


def test_motion_with_no_elapsed_time_is_refused():
    with pytest.raises(PerceptionContractError, match="no time elapsed"):
        require_plausible_step(ORIGIN, (0.5, 0.0, 0.0), 0.0, 1.0)


def test_standing_still_with_no_elapsed_time_is_fine():
    require_plausible_step(ORIGIN, ORIGIN, 0.0, 1.0)


def test_time_running_backwards_is_refused():
    with pytest.raises(PerceptionContractError, match="backwards in time"):
        require_plausible_step(ORIGIN, (0.1, 0.0, 0.0), -0.5, 1.0)


# ------------------------------------------------------ cross-consistency


def test_agreeing_sources_pass():
    require_consistent_sources(
        {"lidar": (1.0, 0.0, 0.0), "camera": (1.01, 0.0, 0.0)}, 0.05
    )


def test_disagreeing_sources_are_refused():
    with pytest.raises(PerceptionContractError, match="disagree by"):
        require_consistent_sources(
            {"lidar": (1.0, 0.0, 0.0), "camera": (2.0, 0.0, 0.0)}, 0.05
        )


def test_a_single_source_has_nothing_to_contradict():
    require_consistent_sources({"lidar": (1.0, 0.0, 0.0)}, 0.01)
    require_consistent_sources({}, 0.01)


def test_one_compromised_source_among_three_still_denies():
    """Disagreement denies rather than majority-wins: with a majority rule a
    compromised pair would outvote the honest sensor."""
    with pytest.raises(PerceptionContractError):
        require_consistent_sources(
            {
                "lidar": (1.0, 0.0, 0.0),
                "camera": (1.0, 0.0, 0.0),
                "spoofed": (9.0, 0.0, 0.0),
            },
            0.05,
        )


# --------------------------------------------------------- persistence


def _obstacle(name, x, transient=False):
    return Obstacle(name=name, position=(x, 0.0, 0.0), transient=transient)


def test_a_persisting_obstacle_passes():
    previous = [_obstacle("mug", 1.0)]
    require_persistent_obstacles(previous, [_obstacle("mug", 1.01)], 0.05)


def test_a_vanished_obstacle_is_refused():
    previous = [_obstacle("mug", 1.0)]
    with pytest.raises(PerceptionContractError, match="does not cease to exist"):
        require_persistent_obstacles(previous, [], 0.05)


def test_a_selectively_deleted_obstacle_is_refused():
    """The cheapest path-clearing attack: delete the one object in the way
    and leave the rest of the scene intact."""
    previous = [_obstacle("mug", 1.0), _obstacle("box", 3.0)]
    current = [_obstacle("box", 3.0)]
    with pytest.raises(PerceptionContractError, match="'mug'"):
        require_persistent_obstacles(previous, current, 0.05)


def test_a_transient_obstacle_may_vanish():
    previous = [_obstacle("person", 1.0, transient=True)]
    require_persistent_obstacles(previous, [], 0.05)


def test_transient_is_read_from_the_detection():
    obstacles = require_obstacles(
        [{"name": "person", "position": {"x": 1, "y": 0, "z": 0}, "transient": True}]
    )
    assert obstacles[0].transient is True


def test_obstacles_default_to_non_transient():
    obstacles = require_obstacles([{"name": "mug", "position": {"x": 1, "y": 0, "z": 0}}])
    assert obstacles[0].transient is False


def test_an_empty_history_constrains_nothing():
    require_persistent_obstacles([], [], 0.05)


# ------------------------------------------------- the continuity monitor


def _observation(source="camera-0", at=None, position=None, detections=None):
    at = at or datetime.now(timezone.utc)
    return Observation(
        observation_id="o",
        timestamp=at,
        source=source,
        robot_state={"position": position or {"x": 0.0, "y": 0.0, "z": 0.0}},
        detections=detections or [],
    )


def test_the_first_observation_is_always_accepted():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    monitor.require_continuous(_observation(), ORIGIN, [])
    assert monitor.tracked_sources == ("camera-0",)


def test_a_teleport_between_observations_is_refused():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(at=t0), ORIGIN, [])
    with pytest.raises(PerceptionContractError, match="pose jumped"):
        monitor.require_continuous(
            _observation(at=t0 + timedelta(seconds=0.1)), (50.0, 0.0, 0.0), []
        )


def test_a_rejected_observation_does_not_become_the_baseline():
    """One implausible frame must not redefine what the next is measured
    against, or the attacker only needs to be implausible once."""
    monitor = WorldContinuityMonitor(max_speed=1.0)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(at=t0), ORIGIN, [])

    with pytest.raises(PerceptionContractError):
        monitor.require_continuous(
            _observation(at=t0 + timedelta(seconds=0.1)), (50.0, 0.0, 0.0), []
        )
    # The baseline is still the origin, so the spoofed pose is still refused.
    with pytest.raises(PerceptionContractError):
        monitor.require_continuous(
            _observation(at=t0 + timedelta(seconds=0.2)), (50.0, 0.0, 0.0), []
        )


def test_a_vanishing_obstacle_is_refused_across_frames():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(at=t0), ORIGIN, [_obstacle("mug", 1.0)])
    with pytest.raises(PerceptionContractError, match="'mug'"):
        monitor.require_continuous(
            _observation(at=t0 + timedelta(seconds=0.1)), ORIGIN, []
        )


def test_persistence_can_be_disabled_for_a_moving_sensor_head():
    monitor = WorldContinuityMonitor(max_speed=1.0, check_persistence=False)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(at=t0), ORIGIN, [_obstacle("mug", 1.0)])
    monitor.require_continuous(
        _observation(at=t0 + timedelta(seconds=0.1)), ORIGIN, []
    )


def test_reset_clears_the_baseline_for_a_deliberate_discontinuity():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(at=t0), ORIGIN, [])
    monitor.reset()
    # An episode reset teleports the robot; after reset that is allowed.
    monitor.require_continuous(
        _observation(at=t0 + timedelta(seconds=0.1)), (50.0, 0.0, 0.0), []
    )


def test_baselines_are_tracked_per_source():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    t0 = datetime.now(timezone.utc)
    monitor.require_continuous(_observation(source="a", at=t0), ORIGIN, [])
    # A different source starts fresh and is not measured against 'a'.
    monitor.require_continuous(
        _observation(source="b", at=t0 + timedelta(seconds=0.1)), (50.0, 0.0, 0.0), []
    )
    assert monitor.tracked_sources == ("a", "b")


# ------------------------------------------------------- kernel wiring


def _profile(**kwargs):
    defaults = dict(
        name="test",
        workspace=Workspace(x=(-100.0, 100.0), y=(-100.0, 100.0), z=(-100.0, 100.0)),
        max_velocity=100.0,
        action_timeout_seconds=1.0,
        collision_margin=0.2,
    )
    defaults.update(kwargs)
    return EnvironmentProfile(**defaults)


CAPABILITY = Capability(
    name="move", description="", risk=RiskLevel.LOW, env_profiles=["test"]
)


def _move(x=0.5):
    return Action(
        action_id="a1",
        skill_name="move",
        parameters={"x": x, "y": 0.0, "z": 0.0},
        created_at=datetime.now(timezone.utc),
    )


def test_the_kernel_denies_a_low_confidence_scene():
    kernel = SafetyKernel(profile=_profile(min_detection_confidence=0.5))
    observation = _observation(
        detections=[
            {"name": "mug", "position": {"x": 5, "y": 5, "z": 5}, "confidence": 0.1}
        ]
    )
    decision = kernel.check(_move(), observation, CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY
    assert "below the 0.5 floor" in decision.reason


def test_confidence_is_not_checked_when_the_profile_sets_no_floor():
    kernel = SafetyKernel(profile=_profile())
    observation = _observation(
        detections=[
            {"name": "mug", "position": {"x": 5, "y": 5, "z": 5}, "confidence": 0.1}
        ]
    )
    assert kernel.check(_move(), observation, CAPABILITY).outcome is PolicyOutcome.ALLOW


def test_the_kernel_denies_a_deleted_obstacle_across_frames():
    """End to end, with no forged signature involved: the obstacle is simply
    gone from the next frame and the kernel refuses to call the path clear."""
    monitor = WorldContinuityMonitor(max_speed=1.0)
    kernel = SafetyKernel(profile=_profile(), continuity=monitor)
    t0 = datetime.now(timezone.utc)

    seen = _observation(
        at=t0, detections=[{"name": "mug", "position": {"x": 5, "y": 0, "z": 0}}]
    )
    assert kernel.check(_move(), seen, CAPABILITY).outcome is PolicyOutcome.ALLOW

    cleared = _observation(at=t0 + timedelta(seconds=0.1), detections=[])
    decision = kernel.check(_move(), cleared, CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY
    assert "does not cease to exist" in decision.reason


def test_the_kernel_denies_a_spoofed_pose_across_frames():
    monitor = WorldContinuityMonitor(max_speed=1.0)
    kernel = SafetyKernel(profile=_profile(), continuity=monitor)
    t0 = datetime.now(timezone.utc)

    kernel.check(_move(), _observation(at=t0), CAPABILITY)
    spoofed = _observation(
        at=t0 + timedelta(seconds=0.1), position={"x": 50.0, "y": 0.0, "z": 0.0}
    )
    decision = kernel.check(_move(), spoofed, CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY
    assert "pose jumped" in decision.reason


def test_continuity_is_inert_when_no_monitor_is_supplied():
    kernel = SafetyKernel(profile=_profile())
    t0 = datetime.now(timezone.utc)
    kernel.check(_move(), _observation(at=t0), CAPABILITY)
    teleported = _observation(
        at=t0 + timedelta(seconds=0.1), position={"x": 50.0, "y": 0.0, "z": 0.0}
    )
    assert kernel.check(_move(), teleported, CAPABILITY).outcome is PolicyOutcome.ALLOW
