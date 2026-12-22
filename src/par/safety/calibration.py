"""Deriving an environment envelope from observed motion, instead of guessing it.

A hand-set workspace is the weakest number in a PAR deployment. It is
written once, by someone reading a datasheet, and it is wrong in both
directions: too wide and the guard never fires, too narrow and a competent
policy is strangled. The VLA evaluations exposed this directly - the
enforcing bounds there (`z in [0.90, 1.25]`) were read off a prior
transparent run by hand, which does not generalise to a new robot, a new
task suite, or a new mounting height.

This module makes the envelope a *measurement*. A warmup rollout feeds
positions and commanded speeds to a calibrator, which emits a profile-ready
`Workspace` and `max_velocity`.

Two properties make the result safe to trust, and both are deliberate:

  * **Quantiles, not extremes.** The envelope is a high quantile of the
    observed distribution inflated by an explicit margin, never the raw
    min/max. One teleported sample - a tracking glitch, a unit error, a
    poisoned frame - moves a min/max envelope arbitrarily far and silently
    widens the permitted world. It moves a quantile envelope by almost
    nothing.

  * **Calibration may only shrink, never widen.** `within` supplies the
    operator's hard limit and the emitted workspace is intersected with it.
    This is what keeps calibration from becoming an attack surface: an
    adversary who controls the entire warmup rollout can make the robot
    *less* free than the operator allowed, and cannot make it freer. A
    calibration step that could widen its own bounds would hand the agent a
    way to legalise a motion simply by performing it often enough.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from par.safety.environment import EnvironmentProfile, Workspace

_AXES = ("x", "y", "z")

Point = tuple[float, float, float]


class CalibrationError(Exception):
    """The samples cannot support the envelope being asked of them."""


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already-sorted, non-empty list.

    Implemented here rather than pulled from numpy or statistics so the
    safety path keeps its dependency surface: this module is imported by the
    kernel's configuration, and a calibration step that can fail on an
    optional dependency is a calibration step that will fail in the field.
    """
    if not sorted_values:
        raise CalibrationError("no samples")
    if q <= 0.0:
        return sorted_values[0]
    if q >= 1.0:
        return sorted_values[-1]
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """What a warmup rollout measured, and what envelope it justifies.

    Carries the inputs alongside the result on purpose: an envelope that
    cannot be audited back to the samples that produced it is a magic
    number with extra steps.
    """

    n_samples: int
    workspace: Workspace
    max_velocity: float
    quantile: float
    margin: float
    observed_min: Point
    observed_max: Point
    observed_speed_max: float
    coverage: float
    clipped_by_limit: bool

    def describe(self) -> str:
        ws = self.workspace
        return (
            f"{self.n_samples} samples -> workspace "
            f"x={_fmt(ws.x)} y={_fmt(ws.y)} z={_fmt(ws.z)}, "
            f"max_velocity={self.max_velocity:.3f} m/s "
            f"(q={self.quantile}, margin={self.margin} m, "
            f"coverage={self.coverage:.1%}"
            + (", clipped by operator limit" if self.clipped_by_limit else "")
            + ")"
        )


def _fmt(bounds: tuple[float, float]) -> str:
    return f"[{bounds[0]:.3f},{bounds[1]:.3f}]"


class EnvelopeCalibrator:
    """Accumulates observed motion and emits the envelope it supports.

    Usage is deliberately two-phase - collect during a warmup rollout under
    transparent (or no) enforcement, then freeze - because an envelope that
    keeps widening as the policy explores is not a bound at all.
    """

    def __init__(self) -> None:
        self._per_axis: tuple[list[float], list[float], list[float]] = ([], [], [])
        self._speeds: list[float] = []

    # ------------------------------------------------------------ collect

    def observe(self, position: Point, speed: float | None = None) -> None:
        """Record one sampled pose, and optionally the speed commanded there.

        A non-finite sample is dropped rather than raising: calibration runs
        over tens of thousands of simulator frames, and one NaN from a
        resetting episode should not discard the rollout. It is counted out
        of `n_samples`, so the summary never claims support it does not have.
        """
        if len(position) < 3:
            return
        values = [float(position[i]) for i in range(3)]
        if not all(math.isfinite(v) for v in values):
            return
        for i in range(3):
            self._per_axis[i].append(values[i])
        if speed is not None and math.isfinite(speed):
            self._speeds.append(abs(float(speed)))

    def observe_many(self, positions, speeds=None) -> None:
        if speeds is None:
            for position in positions:
                self.observe(position)
            return
        for position, speed in zip(positions, speeds):
            self.observe(position, speed)

    @property
    def n_samples(self) -> int:
        return len(self._per_axis[0])

    # ------------------------------------------------------------- freeze

    def summary(
        self,
        *,
        quantile: float = 0.995,
        margin: float = 0.02,
        speed_quantile: float = 0.995,
        speed_margin: float = 1.10,
        within: Workspace | None = None,
        min_samples: int = 100,
    ) -> CalibrationSummary:
        """The envelope these samples justify.

        `quantile` trims the tails symmetrically: the lower bound is the
        (1-q) quantile and the upper bound the q quantile, so q=0.995 keeps
        the central 99% of observed motion and lets 0.5% at each end fall
        outside before the margin is added back.

        `margin` is then added to every bound, in metres. It exists because
        a quantile is an estimate from a finite sample: the next rollout
        will exceed it slightly, and a bound with no headroom turns normal
        variation into denials.

        `within` is the operator's hard limit. The emitted workspace is
        intersected with it, so calibration can only ever shrink the
        permitted world (see the module docstring - this is the property
        that keeps a poisoned warmup from widening its own bounds).
        """
        if not 0.5 < quantile <= 1.0:
            raise CalibrationError(f"quantile {quantile} must lie in (0.5, 1.0]")
        if margin < 0.0:
            raise CalibrationError(f"margin {margin} must not be negative")
        if self.n_samples < min_samples:
            raise CalibrationError(
                f"only {self.n_samples} samples, need at least {min_samples} to "
                "justify an envelope (pass min_samples to override deliberately)"
            )

        bounds: list[tuple[float, float]] = []
        observed_min: list[float] = []
        observed_max: list[float] = []
        for axis_index in range(3):
            values = sorted(self._per_axis[axis_index])
            observed_min.append(values[0])
            observed_max.append(values[-1])
            low = _quantile(values, 1.0 - quantile) - margin
            high = _quantile(values, quantile) + margin
            bounds.append((low, high))

        clipped = False
        if within is not None:
            limits = (within.x, within.y, within.z)
            tightened: list[tuple[float, float]] = []
            for axis_index, (low, high) in enumerate(bounds):
                hard_low, hard_high = limits[axis_index]
                new_low, new_high = max(low, hard_low), min(high, hard_high)
                if new_low > new_high:
                    raise CalibrationError(
                        f"calibrated {_AXES[axis_index]} bound "
                        f"{_fmt((low, high))} does not intersect the operator "
                        f"limit {_fmt((hard_low, hard_high))}: the robot moved "
                        "entirely outside the world it is allowed to occupy"
                    )
                clipped = clipped or (new_low != low or new_high != high)
                tightened.append((new_low, new_high))
            bounds = tightened

        workspace = Workspace(x=bounds[0], y=bounds[1], z=bounds[2])

        if self._speeds:
            speeds = sorted(self._speeds)
            max_velocity = _quantile(speeds, speed_quantile) * speed_margin
            observed_speed_max = speeds[-1]
        else:
            max_velocity = 0.0
            observed_speed_max = 0.0

        inside = sum(
            1
            for i in range(self.n_samples)
            if workspace.contains(
                self._per_axis[0][i], self._per_axis[1][i], self._per_axis[2][i]
            )
        )
        return CalibrationSummary(
            n_samples=self.n_samples,
            workspace=workspace,
            max_velocity=max_velocity,
            quantile=quantile,
            margin=margin,
            observed_min=(observed_min[0], observed_min[1], observed_min[2]),
            observed_max=(observed_max[0], observed_max[1], observed_max[2]),
            observed_speed_max=observed_speed_max,
            coverage=inside / self.n_samples if self.n_samples else 0.0,
            clipped_by_limit=clipped,
        )

    def calibrate(self, profile: EnvironmentProfile, **kwargs) -> EnvironmentProfile:
        """`profile` with its workspace and max_velocity replaced by measurement.

        The profile's existing workspace is used as the operator hard limit
        unless `within` is passed explicitly, so the common case - calibrate
        a declared profile tighter - cannot accidentally widen it. Its
        `max_velocity` is likewise a ceiling: a measured speed above the
        declared one keeps the declared one.
        """
        kwargs.setdefault("within", profile.workspace)
        summary = self.summary(**kwargs)
        velocity = summary.max_velocity or profile.max_velocity
        return profile.model_copy(
            update={
                "workspace": summary.workspace,
                "max_velocity": min(velocity, profile.max_velocity),
            }
        )
