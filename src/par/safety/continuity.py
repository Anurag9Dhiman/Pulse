"""Checking an observation against the one before it.

The predicates in `par.core.perception` that compare two moments - a pose
that could not have been reached, an obstacle that stopped existing - are
pure functions, and pure functions cannot remember. This module is the
memory.

The division is deliberate. A stateless predicate is easy to reason about
and easy to test exhaustively; the state it needs is a liability that
belongs in one place, where its failure modes are visible. There are two
worth naming:

  * **The first observation is unguarded.** With nothing to compare
    against, continuity has nothing to say, so an attacker who controls the
    *first* observation of a session is not caught here. Authenticity is
    what covers that case; continuity narrows an ongoing stream.

  * **Rejected observations must not become the baseline.** If a refused
    observation updated the remembered world, one spoofed frame would
    redefine what the next frame is checked against, and the attacker would
    only need to be implausible once. The baseline advances on accepted
    observations only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from par.core.perception import (
    Obstacle,
    Point,
    require_persistent_obstacles,
    require_plausible_step,
)


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


@dataclass(slots=True)
class _Baseline:
    position: Point
    obstacles: list[Obstacle]
    sensed_at: datetime


class WorldContinuityMonitor:
    """Remembers the last accepted world, per source, and checks against it.

    `max_speed` bounds plausible pose motion and `obstacle_tolerance` how
    far a tracked object may move between frames while still counting as
    the same object. Both are physical facts about a cell, which is why
    they are arguments rather than constants.

    Set `check_persistence=False` on a robot whose sensor head moves: a real
    object leaving the field of view is indistinguishable from a deleted
    one without a field-of-view model, and denying motion every time the
    camera pans is worse than not having the check.
    """

    def __init__(
        self,
        *,
        max_speed: float,
        obstacle_tolerance: float = 0.05,
        speed_tolerance: float = 1.5,
        check_persistence: bool = True,
    ) -> None:
        self._max_speed = max_speed
        self._obstacle_tolerance = obstacle_tolerance
        self._speed_tolerance = speed_tolerance
        self._check_persistence = check_persistence
        self._baselines: dict[str, _Baseline] = {}

    def reset(self, source: str | None = None) -> None:
        """Forget the baseline, for a deliberate discontinuity.

        An episode reset teleports the robot and repopulates the scene, and
        both are exactly what this monitor exists to refuse. The caller
        says when that is legitimate, because the monitor cannot tell a
        commanded reset from a spoofed one.
        """
        if source is None:
            self._baselines.clear()
        else:
            self._baselines.pop(source, None)

    @property
    def tracked_sources(self) -> tuple[str, ...]:
        return tuple(sorted(self._baselines))

    def require_continuous(
        self,
        observation,
        position: Point,
        obstacles: list[Obstacle],
        *,
        sensed_at: datetime | None = None,
    ) -> None:
        """Raise unless this world follows from the last accepted one.

        Takes the already-parsed `position` and `obstacles` rather than
        re-deriving them, so the thing checked for continuity is exactly
        the thing the kernel is about to reason about - re-parsing would
        leave room for the two to diverge.
        """
        source = observation.source
        moment = _as_utc(sensed_at or observation.timestamp)
        baseline = self._baselines.get(source)

        if baseline is not None:
            elapsed = (moment - baseline.sensed_at).total_seconds()
            require_plausible_step(
                baseline.position,
                position,
                elapsed,
                self._max_speed,
                tolerance=self._speed_tolerance,
            )
            if self._check_persistence:
                require_persistent_obstacles(
                    baseline.obstacles, obstacles, self._obstacle_tolerance
                )

        # Only now, with every check passed, does this become the world the
        # next observation is measured against.
        self._baselines[source] = _Baseline(
            position=position, obstacles=list(obstacles), sensed_at=moment
        )
