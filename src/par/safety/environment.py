from __future__ import annotations

import importlib.resources as resources
from pathlib import Path

import yaml
from pydantic import BaseModel


class Workspace(BaseModel):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def contains(self, x: float, y: float, z: float) -> bool:
        return self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1] and self.z[0] <= z <= self.z[1]


class EnvironmentProfile(BaseModel):
    name: str
    workspace: Workspace
    max_velocity: float
    action_timeout_seconds: float
    approval_required: bool = False
    collision_margin: float = 0.2
    # --- perception trust policy ---------------------------------------
    # Both default off, and deliberately so: they express how much a
    # deployment trusts its sensors, which is not a property PAR can
    # choose on its operator's behalf. The failures that are unambiguous
    # bugs - a malformed position, a detection the kernel cannot place, an
    # adapter declaring its own sensor dead - are refused unconditionally
    # by par.core.perception and need no flag.
    #
    # Oldest reading the kernel will reason about, in seconds. None
    # disables the check: there is no defensible universal value, since a
    # 1 Hz lidar and a 1 kHz joint encoder differ by three orders of
    # magnitude.
    observation_max_age_seconds: float | None = None
    # When true, an adapter that declares nothing about a channel's health
    # is treated as unknown rather than healthy, and motion depending on
    # that channel is denied. Off by default so adapters written before
    # the contract keep working; on, it closes the last fail-open path -
    # an adapter that simply forgot to report.
    require_declared_perception: bool = False
    # When true, an observation without a valid integrity envelope is
    # refused: the kernel will reason only about observations signed by the
    # deployment key and not already seen. Off by default, because a robot
    # whose perception stream never leaves a trusted process has nothing to
    # authenticate and would pay the signing cost for nothing. On, it
    # closes the gap the contract alone cannot - an attacker who writes a
    # *well-formed* observation rather than a malformed one. Requires an
    # `ObservationVerifier`; the kernel refuses to start without one rather
    # than denying every action at runtime.
    require_signed_observations: bool = False
    # Lowest detection score the kernel will reason about. None disables
    # the check. A detection below the floor denies rather than being
    # dropped: dropping on low confidence is a fail-open rule an attacker
    # drives by writing a low score onto the one object in the way.
    min_detection_confidence: float | None = None


def load_profile(name: str) -> EnvironmentProfile:
    """Loads a built-in profile (currently "simulation" or "real_robot")."""
    resource = resources.files("par.safety.profiles").joinpath(f"{name}.yaml")
    with resource.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return EnvironmentProfile(**data)


def load_profile_from_path(path: str | Path) -> EnvironmentProfile:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return EnvironmentProfile(**data)
