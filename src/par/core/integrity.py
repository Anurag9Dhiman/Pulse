"""Binding an observation to the sensor that produced it.

The perception contract closes the gap between "I do not know" and "it is
safe". It does not close the gap between "my sensor said this" and
"something on the bus said this". Every predicate in
`par.core.perception` is satisfied perfectly by an observation an attacker
wrote: a well-formed pose, a plausible empty detection list, and a channel
report cheerfully declaring itself available. The contract checks that the
*shape* of the claim is honest, not that the *claimant* is.

That matters because the attack is cheap. A robot's perception stream is
usually a ROS topic, a shared-memory ring, or a socket - none of which
authenticate a publisher by default. An attacker who can write one message
can:

  * **forge** a world ("the table is clear") and have the kernel certify a
    motion through an obstacle it was never told about;
  * **replay** a genuine earlier observation, which is signed, well-formed,
    internally consistent, and describes a world that no longer exists.

This module adds the missing predicate - *this observation came from the
holder of the deployment key, and it is not one I have already seen* - and
does it without the kernel having to trust the transport.

What it is not: a substitute for securing the transport, a defence against
an attacker who has stolen the key, or a guarantee that a *physically*
spoofed sensor (a laser aimed at a lidar) is detected. It raises the bar
from "write one packet" to "compromise the signer", which is the bar the
rest of the system's guarantees already assume.

A note on canonicalisation: the signed bytes are JSON with sorted keys and
no insignificant whitespace. That is deterministic within Python, and
auditable by eye, but a non-Python adapter must reproduce Python's float
repr to interoperate. Deployments that mix languages should sign a
pre-serialised payload rather than re-deriving it on each side.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

SIGNATURE_ALGORITHM = "hmac-sha256"


class IntegrityEnvelope(BaseModel):
    """The authenticity claim travelling with an observation.

    `sequence` is what defeats replay, and it must be strictly increasing
    per source. A nonce alone cannot: a replayed message carries a
    perfectly valid nonce, because it was valid the first time. Gaps are
    permitted - a dropped packet is normal - but a repeat or a regression
    is refused.
    """

    sequence: int
    nonce: str
    signature: str
    algorithm: str = SIGNATURE_ALGORITHM


def _encode(value: Any) -> Any:
    """JSON encoder for the types an observation actually carries."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat()
    if isinstance(value, BaseModel):
        return value.model_dump()
    raise TypeError(f"cannot canonicalise {type(value).__name__} for signing")


def canonical_bytes(
    *,
    observation_id: str,
    timestamp: Any,
    source: str,
    robot_state: dict[str, Any],
    detections: list[Any],
    channels: dict[str, Any],
    sequence: int,
    nonce: str,
) -> bytes:
    """The exact bytes that get signed.

    Every field the kernel reaches a safety decision from is included, and
    the sequence and nonce are included too so neither can be swapped onto
    a different observation. `raw` is deliberately excluded: it is adapter
    scratch space that no safety check consults, and signing it would make
    the signature brittle against harmless vendor churn.

    Keys are sorted and separators are tight, so the mapping from
    observation to bytes is one-to-one. A structure-preserving
    rearrangement - moving a value between two fields, say - changes the
    bytes, which is the property a naive concatenation would lack.
    """
    payload = {
        "observation_id": observation_id,
        "timestamp": timestamp,
        "source": source,
        "robot_state": robot_state,
        "detections": detections,
        "channels": channels,
        "sequence": sequence,
        "nonce": nonce,
    }
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=_encode
    ).encode("utf-8")


def compute_signature(key: bytes, payload: bytes) -> str:
    """HMAC-SHA256 of `payload`, hex-encoded.

    HMAC rather than a bare hash: a bare `sha256(key + payload)` is
    vulnerable to length extension, and an attacker who can append to a
    signed observation can append a detection list.
    """
    if not key:
        raise ValueError("signing key must not be empty")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def new_nonce() -> str:
    return secrets.token_hex(16)


def sign_fields(
    key: bytes,
    *,
    observation_id: str,
    timestamp: Any,
    source: str,
    robot_state: dict[str, Any],
    detections: list[Any],
    channels: dict[str, Any],
    sequence: int,
    nonce: str | None = None,
) -> IntegrityEnvelope:
    """An envelope for these fields, for an adapter that signs at the edge."""
    nonce = nonce or new_nonce()
    payload = canonical_bytes(
        observation_id=observation_id,
        timestamp=timestamp,
        source=source,
        robot_state=robot_state,
        detections=detections,
        channels=channels,
        sequence=sequence,
        nonce=nonce,
    )
    return IntegrityEnvelope(
        sequence=sequence, nonce=nonce, signature=compute_signature(key, payload)
    )


def signatures_match(expected: str, presented: str) -> bool:
    """Constant-time comparison.

    `==` on a hex digest leaks, through timing, how many leading bytes were
    right, which is enough to forge a signature one byte at a time against
    an oracle that will verify as often as asked - and a perception bus
    will.
    """
    return hmac.compare_digest(expected, presented)
