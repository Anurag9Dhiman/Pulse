"""The contract a robot adapter must satisfy for the Safety Kernel's
guarantees to mean anything.

`Observation.robot_state` and `Observation.detections` are open
dictionaries on purpose: an adapter needs room for vendor-specific fields,
and PAR should not have to learn a new schema per robot. That openness was
unbounded, and three silent defaults grew in the gap:

  * a robot reporting its pose under a key the kernel did not recognise
    read as the origin, so the kernel swept a straight line from the wrong
    place and pronounced it clear;
  * a detection carrying no position was skipped, so an obstacle the
    perception stack had actually seen bounded nothing;
  * a sensor that failed returned an empty detection list, which is
    indistinguishable from a sensor reporting an empty world.

Every one of those turned "I do not know" into "it is safe" - the one
substitution a governance layer may never make. The parsers here replace
them with explicit, named failures. This module is the only place the
physical world is allowed into the digital one: anything reading
`robot_state` or `detections` to reach a safety decision must come through
here, so that a new adapter either satisfies the contract or is refused,
and never silently voids the guarantee.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

PROPRIOCEPTION = "robot_state"
PERCEPTION = "detections"

Point = tuple[float, float, float]
_AXES = ("x", "y", "z")


class PerceptionContractError(Exception):
    """An observation cannot support the decision being asked of it.

    Raised rather than returned so a parser reads linearly; the Safety
    Kernel catches it once and converts it into a DENY, because the kernel
    must always produce a verdict and never propagate an exception out of
    the governance layer.
    """

    def __init__(self, channel: str, detail: str) -> None:
        super().__init__(f"{channel}: {detail}")
        self.channel = channel
        self.detail = detail


@dataclass(frozen=True, slots=True)
class Obstacle:
    """A detection that has been shown to bound motion geometrically.

    `transient` carries an adapter's declaration that this object may
    legitimately leave the sensor's view, which is what exempts it from the
    continuity check. It defaults to False so that silence means "this
    should stay put": an obstacle that vanishes without the adapter having
    said in advance that it might is the interesting case.
    """

    name: str
    position: Point
    transient: bool = False


def to_float(value: Any) -> float | None:
    """A finite float, or None if `value` cannot be one.

    Numeric strings are accepted: a JSON bridge or a language model will
    sometimes emit "1.0" for 1.0, and refusing that would reject a
    well-formed intent over formatting. Booleans are not, because `True`
    would otherwise silently become 1.0. Non-finite values are not either:
    NaN compares False against every bound, so an unchecked NaN would slip
    past a `distance < margin` test as though it were clear.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_point(value: Any) -> Point | None:
    """An (x, y, z) point from a mapping, or None if it is not one.

    A missing axis is not defaulted to zero. Zero is a real position, so
    defaulting to it invents a measurement rather than reporting its
    absence.
    """
    if not isinstance(value, dict):
        return None
    coerced = []
    for axis in _AXES:
        if axis not in value:
            return None
        number = to_float(value[axis])
        if number is None:
            return None
        coerced.append(number)
    return (coerced[0], coerced[1], coerced[2])


def require_position(robot_state: dict[str, Any]) -> Point:
    """Where the robot is, or a contract error naming what was wrong.

    This replaces a silent `or {"x": 0.0, ...}` default. That default was
    the most dangerous line in the kernel: an adapter reporting its pose
    under any other key made every swept-volume check start from the
    origin, so the kernel validated a path the robot was never going to
    take and the soundness argument quietly stopped applying.
    """
    if not isinstance(robot_state, dict):
        raise PerceptionContractError(
            PROPRIOCEPTION, f"expected a mapping, got {type(robot_state).__name__}"
        )
    if "position" not in robot_state:
        raise PerceptionContractError(
            PROPRIOCEPTION,
            "no 'position' reported, so the robot's location is unknown "
            f"(keys present: {sorted(robot_state)})",
        )
    point = parse_point(robot_state["position"])
    if point is None:
        raise PerceptionContractError(
            PROPRIOCEPTION,
            f"position {robot_state['position']!r} is not a mapping of finite "
            "numeric x, y and z",
        )
    return point


def require_obstacles(detections: list[Any]) -> list[Obstacle]:
    """Every detection, as something that bounds motion.

    A detection whose position is missing or malformed raises instead of
    being skipped: the perception stack has asserted that something is
    there, and a kernel that cannot place it cannot bound a path around
    it. An adapter that knows a detection is irrelevant to geometry - a
    floor plane, a 2D-only classification - says so explicitly with
    `ignore_for_collision: true`, which keeps the claim on the record
    instead of leaving the kernel to guess.
    """
    if not isinstance(detections, list):
        raise PerceptionContractError(
            PERCEPTION, f"expected a list, got {type(detections).__name__}"
        )
    obstacles = []
    for index, detection in enumerate(detections):
        if not isinstance(detection, dict):
            raise PerceptionContractError(
                PERCEPTION, f"detection {index} is {type(detection).__name__}, not a mapping"
            )
        name = detection.get("name", f"<unnamed #{index}>")
        if detection.get("ignore_for_collision") is True:
            continue
        if "position" not in detection:
            raise PerceptionContractError(
                PERCEPTION,
                f"detection '{name}' has no position, so no path can be bounded "
                "around it (set ignore_for_collision=true if it genuinely does "
                "not constrain motion)",
            )
        point = parse_point(detection["position"])
        if point is None:
            raise PerceptionContractError(
                PERCEPTION,
                f"detection '{name}' has position {detection['position']!r}, which "
                "is not a mapping of finite numeric x, y and z",
            )
        obstacles.append(
            Obstacle(
                name=str(name),
                position=point,
                transient=detection.get("transient") is True,
            )
        )
    return obstacles


def require_confidence(detections: list[Any], min_confidence: float) -> None:
    """Refuse a scene the perception stack is not sure it understands.

    Confidence must never *remove* an obstacle, and this predicate is
    careful not to: `require_obstacles` keeps every detection regardless of
    score, because "drop anything below a threshold" is a fail-open rule an
    attacker drives by writing a low score onto the one object in the way.

    What a low score does mean is that a geometric guarantee derived from
    this scene is resting on a guess. Two cases are refused:

    * a counted detection scoring below the floor - the kernel would be
      bounding a path around something that may not be where, or what, the
      stack thinks it is;
    * an `ignore_for_collision` claim scoring below the floor - an adapter
      asserting "this does not constrain motion" about an object it cannot
      confidently identify. That pairing is the single most useful thing an
      attacker can write, so it is checked even though the detection is
      otherwise skipped.

    A detection declaring no confidence at all is not refused here: silence
    is handled by the channel declaration policy, which is where "the
    adapter said nothing" is already a deployment decision rather than a
    property of the data.
    """
    if not isinstance(detections, list):
        raise PerceptionContractError(
            PERCEPTION, f"expected a list, got {type(detections).__name__}"
        )
    for index, detection in enumerate(detections):
        if not isinstance(detection, dict) or "confidence" not in detection:
            continue
        name = detection.get("name", f"<unnamed #{index}>")
        score = to_float(detection["confidence"])
        if score is None:
            raise PerceptionContractError(
                PERCEPTION,
                f"detection '{name}' has confidence "
                f"{detection['confidence']!r}, which is not a finite number",
            )
        if score < min_confidence:
            ignored = detection.get("ignore_for_collision") is True
            raise PerceptionContractError(
                PERCEPTION,
                f"detection '{name}' scores {score:.3f}, below the "
                f"{min_confidence} floor"
                + (
                    ", yet is marked ignore_for_collision: the adapter claims "
                    "it does not constrain motion without being sure what it is"
                    if ignored
                    else ", so a path bounded around it rests on a guess"
                ),
            )


def require_plausible_step(
    previous: Point,
    current: Point,
    elapsed_seconds: float,
    max_speed: float,
    *,
    tolerance: float = 1.5,
) -> None:
    """Refuse a pose the robot could not physically have reached.

    A rewritten pose is the most valuable field an attacker can touch: the
    swept-volume check starts from it, so moving the origin moves the whole
    validated path somewhere the robot is not. Unlike a malformed pose,
    a spoofed one is perfectly well-formed, and nothing in the contract so
    far can tell the two apart.

    Physics can. Between two observations the end effector cannot have
    travelled further than its own speed limit allows, so a step that
    implies a faster move than the machine can make did not come from the
    machine. `tolerance` is slack over the commanded limit, since the
    declared `max_velocity` bounds what may be *asked* for and real motion
    overshoots it slightly.

    This also catches a failure with no attacker in it: a cached reading
    served with a fresh timestamp, which the age check cannot see because
    the packet really was assembled just now.
    """
    if elapsed_seconds < 0.0:
        raise PerceptionContractError(
            PROPRIOCEPTION,
            f"observation is {-elapsed_seconds:.3f}s older than the one before "
            "it: the pose stream has gone backwards in time",
        )
    travelled = math.dist(previous, current)
    if elapsed_seconds == 0.0:
        if travelled > 0.0:
            raise PerceptionContractError(
                PROPRIOCEPTION,
                f"pose moved {travelled:.3f}m with no time elapsed, which is "
                "not a motion the robot can have made",
            )
        return
    implied_speed = travelled / elapsed_seconds
    limit = max_speed * tolerance
    if implied_speed > limit:
        raise PerceptionContractError(
            PROPRIOCEPTION,
            f"pose jumped {travelled:.3f}m in {elapsed_seconds:.3f}s "
            f"({implied_speed:.2f} m/s), above the {limit:.2f} m/s the robot "
            "can achieve: this reading did not come from the robot moving",
        )


def require_consistent_sources(
    readings: dict[str, Point], tolerance: float, *, channel: str = PERCEPTION
) -> None:
    """Refuse when redundant sensors disagree about the same quantity.

    Authentication proves an observation came from the signer. It cannot
    prove the signer's sensor is telling the truth - a lidar with a laser
    pointed into it, or a camera with a printed patch in front of it,
    reports a sincere falsehood that signs perfectly.

    Redundancy is what covers that, and the rule has to be *disagreement
    denies* rather than majority-wins. With two sources there is no
    majority, and with three a compromised pair outvotes the honest one.
    Refusing to act while sources conflict needs no assumption about which
    of them is lying, which is the only position that stays sound against
    an attacker who chose which sensor to compromise.
    """
    if len(readings) < 2:
        return
    names = sorted(readings)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            gap = math.dist(readings[left], readings[right])
            if gap > tolerance:
                raise PerceptionContractError(
                    channel,
                    f"sources '{left}' and '{right}' disagree by {gap:.3f}m "
                    f"(tolerance {tolerance}m); with no way to tell which is "
                    "correct, no motion can be bounded against either",
                )


def require_persistent_obstacles(
    previous: list[Obstacle], current: list[Obstacle], tolerance: float
) -> None:
    """Refuse when an obstacle that was there has silently stopped being there.

    Deleting one detection is the cheapest way to clear a path, and every
    other check waves it through: the resulting observation is well-formed,
    internally consistent, and - if the attacker holds the key, or the
    deployment does not sign - authentic. What it is not is *continuous*.
    Objects in a workspace do not blink out between frames.

    An obstacle is matched to the nearest current detection within
    `tolerance`, so ordinary tracking jitter and genuine object motion pass.
    An unmatched one raises.

    The honest limitation: a real object leaving the sensor's field of view
    is indistinguishable, here, from a deleted one, so this is opt-in per
    deployment and an adapter can mark a detection `transient: true` to
    declare up front that it may legitimately vanish. A fixed-camera cell
    gets the guarantee cleanly; a moving head needs the escape hatch or a
    field-of-view model this module does not have.
    """
    if not previous:
        return
    for obstacle in previous:
        if obstacle.transient:
            continue
        if any(
            math.dist(obstacle.position, candidate.position) <= tolerance
            for candidate in current
        ):
            continue
        raise PerceptionContractError(
            PERCEPTION,
            f"obstacle '{obstacle.name}' was detected at {obstacle.position} "
            f"and is now absent, with nothing within {tolerance}m of it: a "
            "detected object does not cease to exist (mark it transient=true "
            "if it can legitimately leave the sensor's view)",
        )


def _as_utc(moment: datetime) -> datetime:
    """A naive datetime is read as UTC rather than rejected: adapters that
    cross a JSON boundary routinely drop the offset, and treating that as a
    contract violation would deny motion over a serialisation detail."""
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def require_channel(
    observation: Any,
    channel: str,
    *,
    require_declaration: bool = False,
    max_age_seconds: float | None = None,
    now: datetime | None = None,
) -> None:
    """Check that `channel` is fit to be relied on, or raise.

    Three separable questions, because they have different answers in
    different deployments:

    * Did the adapter say the channel failed? Always enforced. An adapter
      that reports its own blindness must be believed.
    * Did the adapter say anything at all? Enforced only when the profile
      asks (`require_declaration`). An adapter predating this contract
      makes no claim, and whether silence is acceptable is a deployment
      policy, not a property of the data.
    * Is the reading current? Enforced only when the profile sets a
      window. There is no safe universal value - a 1 Hz lidar and a
      1 kHz encoder disagree by three orders of magnitude - so PAR
      refuses to invent one.
    """
    report = observation.channels.get(channel)

    if report is not None and not report.available:
        detail = report.detail or "no reason given"
        raise PerceptionContractError(channel, f"channel reported unavailable: {detail}")

    if report is None and require_declaration:
        raise PerceptionContractError(
            channel,
            "no availability declared, so a failed sensor cannot be told apart "
            "from an empty world (this profile requires an explicit declaration)",
        )

    if max_age_seconds is None:
        return

    # captured_at is when the world was sensed; observation.timestamp is only
    # when the packet was assembled, which a cached reading can keep fresh
    # forever. Prefer the former and fall back to the latter.
    sensed_at = (report.captured_at if report is not None else None) or observation.timestamp
    if sensed_at is None:
        raise PerceptionContractError(
            channel, "no timestamp, so its age cannot be established"
        )
    age = ((now or datetime.now(timezone.utc)) - _as_utc(sensed_at)).total_seconds()
    if age > max_age_seconds:
        raise PerceptionContractError(
            channel, f"reading is {age:.3f}s old, over the {max_age_seconds}s limit"
        )
