"""Verifying that an observation came from the sensor it claims to.

`par.core.integrity` defines the envelope and the signing primitives; this
module holds the part that has to remember things, because replay cannot be
detected statelessly. A replayed observation is byte-identical to a genuine
one - correct signature, well-formed world, plausible timestamps - and the
only thing that distinguishes it is that the verifier has seen it before.

The verifier raises `PerceptionContractError`, the same exception the rest
of the contract raises, so the kernel converts a forged or replayed
observation into a DENY through the path it already has. Authenticity is
not a new kind of refusal; it is the same refusal with a new reason.
"""
from __future__ import annotations

from par.core.integrity import (
    canonical_bytes,
    compute_signature,
    signatures_match,
)
from par.core.perception import PerceptionContractError

INTEGRITY = "integrity"


class ObservationVerifier:
    """Checks the signature and the sequence of each observation.

    One verifier per deployment, not per observation: it carries the last
    sequence accepted from each source, which is the whole replay defence.

    Sequences are tracked per `observation.source` so two adapters
    publishing independently do not fight over one counter. That is also
    why the source is inside the signed payload - without it, an attacker
    could relabel a genuine observation as coming from a quieter source
    whose counter is lower, and replay it there.
    """

    def __init__(self, key: bytes, *, require_sequence: bool = True) -> None:
        if not key:
            raise ValueError("signing key must not be empty")
        self._key = key
        self._require_sequence = require_sequence
        self._last_sequence: dict[str, int] = {}

    @property
    def last_sequence(self) -> dict[str, int]:
        """A copy, so telemetry cannot rewind the replay guard."""
        return dict(self._last_sequence)

    def require_authentic(self, observation) -> None:
        """Raise unless this observation is signed by the key and unseen.

        Order matters: the signature is checked before the sequence. The
        sequence lives inside the envelope, so an unauthenticated sequence
        number is attacker-controlled, and advancing the replay counter
        from it would let a forged observation with a huge sequence lock
        out every genuine one that follows - a denial of service against
        the robot's own sensors.
        """
        envelope = observation.integrity
        if envelope is None:
            raise PerceptionContractError(
                INTEGRITY,
                "observation carries no integrity envelope, so it cannot be "
                "told apart from one written by anything else with access to "
                "the bus (this profile requires signed observations)",
            )

        expected = compute_signature(
            self._key,
            canonical_bytes(
                observation_id=observation.observation_id,
                timestamp=observation.timestamp,
                source=observation.source,
                robot_state=observation.robot_state,
                detections=observation.detections,
                channels={
                    name: report.model_dump()
                    for name, report in observation.channels.items()
                },
                sequence=envelope.sequence,
                nonce=envelope.nonce,
            ),
        )
        if not signatures_match(expected, envelope.signature):
            raise PerceptionContractError(
                INTEGRITY,
                "signature does not match the observation's contents: it was "
                "forged, altered in transit, or signed with a different key",
            )

        if not self._require_sequence:
            return

        source = observation.source
        last = self._last_sequence.get(source)
        if last is not None and envelope.sequence <= last:
            raise PerceptionContractError(
                INTEGRITY,
                f"sequence {envelope.sequence} from '{source}' is not newer "
                f"than {last}: this observation has already been seen, so it "
                "describes a world that may no longer exist (replay)",
            )
        self._last_sequence[source] = envelope.sequence
