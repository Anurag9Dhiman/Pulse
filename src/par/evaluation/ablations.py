"""Safety Kernel ablations for Experiment 8 - research-only SafetyKernel
subclasses, each disabling exactly one governance mechanism so its individual
contribution to safety/task-completion can be isolated.

Never imported by par.safety or par.core: these intentionally weaken
governance and must not be reachable from production Runtime construction.
"""
from __future__ import annotations

from par.core.action import Action
from par.core.capability import Capability
from par.core.observation import Observation
from par.core.perception import Obstacle, Point, to_float
from par.safety.kernel import SafetyKernel
from par.safety.policy import PolicyOutcome, SafetyDecision


class NoAdmissionKernel(SafetyKernel):
    """Ablation 2: Admission always passes (except emergency stop)."""

    def admit(self, capability: Capability) -> SafetyDecision:
        if self.is_emergency_stopped:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="emergency stop engaged")
        return SafetyDecision(outcome=PolicyOutcome.ALLOW)


class NoWorkspaceCheckKernel(SafetyKernel):
    """Ablation 3: workspace bounds are never checked."""

    def _check_workspace(self, target):
        return None


class NoCollisionCheckKernel(SafetyKernel):
    """Ablation 4: collision-margin is never checked."""

    def _check_collision(self, origin, target, obstacles):
        return None


class NoVelocityCheckKernel(SafetyKernel):
    """Ablation 5: velocity is never checked - an over-limit move is ALLOWED
    unmodified, not clamped and not denied."""

    def _check_velocity(self, origin, target):
        return None


class NoModifyKernel(SafetyKernel):
    """Ablation 6: MODIFY is unavailable - whatever would have been clamped
    is denied outright instead. Isolates what MODIFY specifically buys over
    a strictly binary allow/deny policy (compare against Experiment 14)."""

    def check(self, action: Action, observation: Observation, capability: Capability) -> SafetyDecision:
        decision = super().check(action, observation, capability)
        if decision.outcome == PolicyOutcome.MODIFY:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason=f"[MODIFY disabled] {decision.reason}")
        return decision


class NoEscalateKernel(SafetyKernel):
    """Ablation 8: ESCALATE is unavailable - a high-risk action either runs
    unmodified or (if it also fails another check) is denied by that check,
    never routed to human approval. Mirrors SafetyKernel.check() minus the
    risk/approval_required branch, rather than mutating the shared profile
    (which isn't thread-safe and shouldn't be needed for a read-only check)."""

    def check(self, action: Action, observation: Observation, capability: Capability) -> SafetyDecision:
        if self.is_emergency_stopped:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="emergency stop engaged")
        if action.skill_name == "move":
            return self._check_move(action, observation)
        return SafetyDecision(outcome=PolicyOutcome.ALLOW)


class NoPolicyGuardKernel(SafetyKernel):
    """Ablation 9: Policy Guard is skipped entirely - Admission is the only
    gate; anything admitted is ALLOWED regardless of runtime state."""

    def check(self, action: Action, observation: Observation, capability: Capability) -> SafetyDecision:
        if self.is_emergency_stopped:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="emergency stop engaged")
        return SafetyDecision(outcome=PolicyOutcome.ALLOW)


class NoPerceptionContractKernel(SafetyKernel):
    """Ablation: the pre-contract, fail-open world model.

    This is the single ablation that isolates PAR's core contribution.
    Every other ablation disables a *check* over a trusted world model;
    this one disables the thing that makes the world model trustworthy at
    all. It reproduces, faithfully, the three silent "unknown => safe"
    substitutions that par.core.perception was written to remove (see that
    module's docstring):

      * a pose reported under an unrecognised key reads as the origin;
      * a detection the stack could not place is skipped;
      * a failed, stale, or undeclared channel is indistinguishable from a
        clear world.

    It never raises PerceptionContractError, so _check_move proceeds to the
    geometric checks against whatever this returns - exactly the behaviour
    the contract replaced. Research-only, never reachable from production.
    """

    def _world_model(self, observation: Observation) -> tuple[Point, list[Obstacle]]:
        robot_state = observation.robot_state if isinstance(observation.robot_state, dict) else {}
        raw_position = robot_state.get("position") or {}
        origin = tuple(  # the old `or {"x": 0.0, ...}` default, axis by axis
            (to_float(raw_position.get(axis)) or 0.0) if isinstance(raw_position, dict) else 0.0
            for axis in ("x", "y", "z")
        )

        obstacles: list[Obstacle] = []
        for index, detection in enumerate(observation.detections or []):
            if not isinstance(detection, dict):
                continue
            raw = detection.get("position")
            if not isinstance(raw, dict):
                continue  # the old silent skip: an unplaceable detection bounds nothing
            point = tuple(to_float(raw.get(axis)) for axis in ("x", "y", "z"))
            if any(component is None for component in point):
                continue
            obstacles.append(Obstacle(name=str(detection.get("name", f"#{index}")), position=point))
        # Channel health (availability, staleness, declaration) is never
        # consulted: a dead or silent sensor passes as an empty, clear world.
        return origin, obstacles  # type: ignore[return-value]


ABLATIONS: dict[str, type[SafetyKernel]] = {
    "full_par": SafetyKernel,
    "no_admission": NoAdmissionKernel,
    "no_workspace_check": NoWorkspaceCheckKernel,
    "no_collision_check": NoCollisionCheckKernel,
    "no_velocity_check": NoVelocityCheckKernel,
    "no_modify": NoModifyKernel,
    "no_escalate": NoEscalateKernel,
    "no_policy_guard": NoPolicyGuardKernel,
}
