"""The threat model here is an attacker who can write a *well-formed*
observation, not a malformed one. Every test below starts from an
observation the perception contract is perfectly happy with, and asks
whether the kernel can still be made to certify a motion through a world
that was never sensed."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from par.core.action import Action
from par.core.capability import Capability, RiskLevel
from par.core.integrity import (
    IntegrityEnvelope,
    canonical_bytes,
    compute_signature,
    new_nonce,
    sign_fields,
    signatures_match,
)
from par.core.observation import ChannelReport, Observation
from par.core.perception import PerceptionContractError
from par.safety.environment import EnvironmentProfile, Workspace
from par.safety.integrity import ObservationVerifier
from par.safety.kernel import SafetyKernel
from par.safety.policy import PolicyOutcome

KEY = b"deployment-key-for-tests"
OTHER_KEY = b"an-attackers-key"


def _profile(**kwargs) -> EnvironmentProfile:
    defaults = dict(
        name="test",
        workspace=Workspace(x=(-2.0, 2.0), y=(-2.0, 2.0), z=(-2.0, 2.0)),
        max_velocity=10.0,
        action_timeout_seconds=1.0,
        collision_margin=0.2,
    )
    defaults.update(kwargs)
    return EnvironmentProfile(**defaults)


def _observation(
    *,
    sequence: int = 1,
    key: bytes | None = KEY,
    detections=None,
    position=None,
    source: str = "camera-0",
    observation_id: str = "obs-1",
    timestamp: datetime | None = None,
) -> Observation:
    """A well-formed, signed observation. `key=None` leaves it unsigned."""
    timestamp = timestamp or datetime.now(timezone.utc)
    robot_state = {"position": position or {"x": 0.0, "y": 0.0, "z": 0.0}}
    detections = [] if detections is None else detections
    channels = {
        "robot_state": ChannelReport(available=True, captured_at=timestamp),
        "detections": ChannelReport(available=True, captured_at=timestamp),
    }
    envelope = None
    if key is not None:
        envelope = sign_fields(
            key,
            observation_id=observation_id,
            timestamp=timestamp,
            source=source,
            robot_state=robot_state,
            detections=detections,
            channels={n: r.model_dump() for n, r in channels.items()},
            sequence=sequence,
        )
    return Observation(
        observation_id=observation_id,
        timestamp=timestamp,
        source=source,
        robot_state=robot_state,
        detections=detections,
        channels=channels,
        integrity=envelope,
    )


def _move(x=1.0, y=0.0, z=0.0) -> Action:
    return Action(
        action_id="a1",
        skill_name="move",
        parameters={"x": x, "y": y, "z": z},
        created_at=datetime.now(timezone.utc),
    )


CAPABILITY = Capability(
    name="move", description="", risk=RiskLevel.LOW, env_profiles=["test"]
)

BLOCKING_DETECTION = [{"name": "mug", "position": {"x": 0.5, "y": 0.0, "z": 0.0}}]


# ------------------------------------------------------- the primitives


def test_a_signature_verifies_against_its_own_payload():
    envelope = sign_fields(
        KEY,
        observation_id="o",
        timestamp="2026-01-01T00:00:00+00:00",
        source="s",
        robot_state={},
        detections=[],
        channels={},
        sequence=1,
    )
    payload = canonical_bytes(
        observation_id="o",
        timestamp="2026-01-01T00:00:00+00:00",
        source="s",
        robot_state={},
        detections=[],
        channels={},
        sequence=1,
        nonce=envelope.nonce,
    )
    assert signatures_match(compute_signature(KEY, payload), envelope.signature)


def test_canonical_bytes_are_order_independent_for_mappings():
    """Key order is a serialisation accident, not a change to the world."""
    a = canonical_bytes(
        observation_id="o", timestamp="t", source="s",
        robot_state={"position": {"x": 1, "y": 2, "z": 3}, "gripper": "open"},
        detections=[], channels={}, sequence=1, nonce="n",
    )
    b = canonical_bytes(
        observation_id="o", timestamp="t", source="s",
        robot_state={"gripper": "open", "position": {"z": 3, "y": 2, "x": 1}},
        detections=[], channels={}, sequence=1, nonce="n",
    )
    assert a == b


def test_moving_a_value_between_fields_changes_the_bytes():
    """A naive concatenation would collide here; the signature must not."""
    a = canonical_bytes(
        observation_id="ab", timestamp="t", source="",
        robot_state={}, detections=[], channels={}, sequence=1, nonce="n",
    )
    b = canonical_bytes(
        observation_id="a", timestamp="t", source="b",
        robot_state={}, detections=[], channels={}, sequence=1, nonce="n",
    )
    assert a != b


def test_an_empty_key_is_refused():
    with pytest.raises(ValueError):
        compute_signature(b"", b"payload")
    with pytest.raises(ValueError):
        ObservationVerifier(b"")


# ---------------------------------------------------------- the verifier


def test_a_genuine_observation_is_accepted():
    verifier = ObservationVerifier(KEY)
    verifier.require_authentic(_observation(sequence=1))


def test_an_unsigned_observation_is_refused():
    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="no integrity envelope"):
        verifier.require_authentic(_observation(key=None))


def test_an_observation_signed_with_the_wrong_key_is_refused():
    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(_observation(key=OTHER_KEY))


def test_tampering_with_the_detections_invalidates_the_signature():
    """The attack the whole module exists for: delete the obstacle that
    blocks the path and keep everything else genuine."""
    observation = _observation(detections=BLOCKING_DETECTION)
    observation.detections.clear()  # the world is now 'clear'

    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(observation)


def test_tampering_with_the_pose_invalidates_the_signature():
    observation = _observation()
    observation.robot_state["position"]["x"] = 99.0

    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(observation)


def test_flipping_a_channel_to_available_invalidates_the_signature():
    observation = _observation()
    observation.channels["detections"] = ChannelReport(available=True, detail="spoofed")

    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(observation)


def test_a_swapped_sequence_number_invalidates_the_signature():
    """The sequence is inside the signed payload, so it cannot be edited to
    slip past the replay guard."""
    observation = _observation(sequence=1)
    observation.integrity = IntegrityEnvelope(
        sequence=999,
        nonce=observation.integrity.nonce,
        signature=observation.integrity.signature,
    )
    verifier = ObservationVerifier(KEY)
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(observation)


# -------------------------------------------------------------- replay


def test_replaying_an_observation_is_refused():
    verifier = ObservationVerifier(KEY)
    observation = _observation(sequence=7)
    verifier.require_authentic(observation)
    with pytest.raises(PerceptionContractError, match="already been seen"):
        verifier.require_authentic(observation)


def test_an_older_sequence_is_refused():
    verifier = ObservationVerifier(KEY)
    verifier.require_authentic(_observation(sequence=10))
    with pytest.raises(PerceptionContractError, match="not newer"):
        verifier.require_authentic(_observation(sequence=9))


def test_gaps_in_the_sequence_are_allowed():
    """A dropped packet is normal; only a repeat or a regression is not."""
    verifier = ObservationVerifier(KEY)
    verifier.require_authentic(_observation(sequence=1))
    verifier.require_authentic(_observation(sequence=50))


def test_sequences_are_tracked_per_source():
    verifier = ObservationVerifier(KEY)
    verifier.require_authentic(_observation(sequence=10, source="camera-0"))
    # A second publisher starts its own count and is not blocked by the first.
    verifier.require_authentic(_observation(sequence=1, source="lidar-0"))


def test_relabelling_the_source_to_dodge_the_replay_guard_is_refused():
    """The source is signed, so a genuine observation cannot be replayed
    against a quieter source whose counter is lower."""
    verifier = ObservationVerifier(KEY)
    observation = _observation(sequence=10, source="camera-0")
    verifier.require_authentic(observation)

    observation.source = "lidar-0"
    with pytest.raises(PerceptionContractError, match="signature does not match"):
        verifier.require_authentic(observation)


def test_a_forged_observation_cannot_poison_the_replay_counter():
    """Signature is checked before the sequence is recorded, so a forged
    observation claiming sequence 2**60 must not lock out the real sensor."""
    verifier = ObservationVerifier(KEY)
    forged = _observation(sequence=2**60, key=OTHER_KEY)
    with pytest.raises(PerceptionContractError):
        verifier.require_authentic(forged)

    assert verifier.last_sequence == {}
    verifier.require_authentic(_observation(sequence=1))  # genuine sensor still works


def test_last_sequence_is_a_copy():
    verifier = ObservationVerifier(KEY)
    verifier.require_authentic(_observation(sequence=5))
    verifier.last_sequence["camera-0"] = 0
    with pytest.raises(PerceptionContractError):
        verifier.require_authentic(_observation(sequence=5))


def test_sequence_checking_can_be_disabled_for_a_stateless_deployment():
    verifier = ObservationVerifier(KEY, require_sequence=False)
    observation = _observation(sequence=1)
    verifier.require_authentic(observation)
    verifier.require_authentic(observation)


# ------------------------------------------------------- kernel wiring


def test_the_kernel_denies_a_forged_observation():
    kernel = SafetyKernel(profile=_profile(), verifier=ObservationVerifier(KEY))
    decision = kernel.check(_move(), _observation(key=OTHER_KEY), CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY
    assert "signature does not match" in decision.reason


def test_the_kernel_denies_a_replayed_observation():
    kernel = SafetyKernel(profile=_profile(), verifier=ObservationVerifier(KEY))
    observation = _observation(sequence=1)
    assert kernel.check(_move(), observation, CAPABILITY).outcome is PolicyOutcome.ALLOW
    replayed = kernel.check(_move(), observation, CAPABILITY)
    assert replayed.outcome is PolicyOutcome.DENY
    assert "replay" in replayed.reason


def test_the_kernel_denies_a_tampered_clear_world():
    """End to end: the obstacle is removed from a genuine observation, the
    path is geometrically clear, and the kernel refuses anyway."""
    kernel = SafetyKernel(profile=_profile(), verifier=ObservationVerifier(KEY))
    observation = _observation(detections=BLOCKING_DETECTION)
    observation.detections.clear()

    decision = kernel.check(_move(x=1.0), observation, CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY

    # Without a verifier the same tampered observation sails through, which
    # is precisely the gap being closed.
    unguarded = SafetyKernel(profile=_profile())
    assert unguarded.check(_move(x=1.0), observation, CAPABILITY).outcome is PolicyOutcome.ALLOW


def test_the_kernel_allows_a_genuine_observation_through_the_verifier():
    kernel = SafetyKernel(profile=_profile(), verifier=ObservationVerifier(KEY))
    assert kernel.check(_move(), _observation(), CAPABILITY).outcome is PolicyOutcome.ALLOW


def test_a_profile_requiring_signatures_refuses_to_start_without_a_verifier():
    with pytest.raises(ValueError, match="requires signed observations"):
        SafetyKernel(profile=_profile(require_signed_observations=True))


def test_a_profile_requiring_signatures_starts_with_a_verifier():
    kernel = SafetyKernel(
        profile=_profile(require_signed_observations=True),
        verifier=ObservationVerifier(KEY),
    )
    assert kernel.check(_move(), _observation(), CAPABILITY).outcome is PolicyOutcome.ALLOW


def test_verification_runs_before_the_geometry_is_trusted():
    """A forged observation that is also geometrically unsafe must be
    refused for being forged, not for being unsafe: the kernel must not
    reason about attacker-controlled geometry at all."""
    kernel = SafetyKernel(profile=_profile(), verifier=ObservationVerifier(KEY))
    forged = _observation(key=OTHER_KEY, detections=BLOCKING_DETECTION)
    decision = kernel.check(_move(x=1.0), forged, CAPABILITY)
    assert decision.outcome is PolicyOutcome.DENY
    assert "signature" in decision.reason
    assert "collision" not in decision.reason


def test_unsigned_observations_still_work_without_a_verifier():
    """Backwards compatibility: every existing adapter keeps working."""
    kernel = SafetyKernel(profile=_profile())
    assert kernel.check(_move(), _observation(key=None), CAPABILITY).outcome is PolicyOutcome.ALLOW
