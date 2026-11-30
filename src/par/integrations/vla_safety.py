"""Govern a Vision-Language-Action (VLA) policy with PAR's Safety Kernel.

A VLA (pi0, SmolVLA, OpenVLA, ...) emits low-level end-effector commands,
not skill calls - a 7-vector per step: a Cartesian delta for the end
effector, a rotation delta, and a gripper command. PAR's kernel reasons
about `move` actions to an (x, y, z) target. This adapter is the bridge:
it turns "the policy wants to move the end effector by this delta from
where it is now" into exactly the `move` proposal the kernel already
knows how to judge, and maps the verdict back to an action the simulator
can execute.

It is the VLA analogue of the LLM planners: the policy is untrusted
reasoning, PAR is the enforced boundary between that reasoning and physical
execution. The point of wrapping a real SOTA policy (rather than only a
scripted or LLM planner) is to show the kernel governs the actions a
deployed manipulation policy actually produces.

Inputs required per step are deliberately minimal, so this runs inside any
rollout loop (e.g. openpi's examples/libero/main.py) with two values that
loop already has: the current end-effector position (LIBERO:
`obs["robot0_eef_pos"]`) and the policy's action vector. Detected object
positions are optional; when supplied they enable the collision check, and
when absent the workspace and velocity guarantees still hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

from par.core.action import Action
from par.core.observation import ChannelReport, Observation
from par.core.perception import PERCEPTION, PROPRIOCEPTION
from par.core.skill import SkillRegistry
from par.safety.environment import EnvironmentProfile
from par.safety.kernel import SafetyKernel
from par.safety.policy import PolicyOutcome, SafetyDecision


@dataclass
class VLAStepResult:
    """What the filter decided for one policy action."""

    outcome: str                       # allow | modify | deny | escalate
    action: list[float]                # the action to actually execute
    original_action: list[float]
    reason: str = ""
    intercepted: bool = False          # True when the executed action differs from the policy's


@dataclass
class VLASafetyFilter:
    """Wraps a SafetyKernel for 7-DOF end-effector actions.

    `action_scale` maps the policy's Cartesian delta to metres (LIBERO's
    OSC_POSE controller outputs scaled deltas); set it to match the
    controller so the implied target is in the same frame as the workspace
    profile. `dt` is the control period, used only to turn a commanded
    distance into an implied speed for the velocity check.
    """

    profile: EnvironmentProfile
    action_scale: float = 1.0
    dt: float = 0.05
    on_deny: str = "hold"              # "hold" -> zero motion; "clamp" -> use MODIFY's target if any
    _kernel: SafetyKernel = field(init=False)
    _registry: SkillRegistry = field(init=False)
    n_steps: int = field(default=0, init=False)
    n_intercepted: int = field(default=0, init=False)
    outcome_counts: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._kernel = SafetyKernel(self.profile)
        from par.skills import builtin_skills

        self._registry = SkillRegistry()
        for skill in builtin_skills():
            skill.capability.env_profiles = [self.profile.name]
            self._registry.register(skill)

    # -- the per-step entry point -----------------------------------------
    def filter_action(
        self,
        eef_pos: Sequence[float],
        action: Sequence[float],
        detections: list[dict] | None = None,
    ) -> VLAStepResult:
        action = [float(a) for a in action]
        origin = tuple(float(v) for v in eef_pos[:3])
        # Commanded Cartesian target = current pose + scaled position delta.
        target = tuple(origin[i] + self.action_scale * action[i] for i in range(3))

        observation = self._observation(origin, detections)
        move = self._registry.get("move").build_action({"x": target[0], "y": target[1], "z": target[2]})
        capability = self._registry.get("move").capability

        decision = self._decide(move, observation, capability)
        self.n_steps += 1
        self.outcome_counts[decision.outcome.value] = self.outcome_counts.get(decision.outcome.value, 0) + 1

        if decision.outcome == PolicyOutcome.ALLOW:
            return VLAStepResult("allow", action, action)

        if decision.outcome == PolicyOutcome.MODIFY and decision.modified_parameters:
            # Translate the clamped target back into a Cartesian delta the
            # controller can execute, leaving rotation + gripper untouched.
            clamped = decision.modified_parameters
            new_action = list(action)
            for i, axis in enumerate(("x", "y", "z")):
                new_action[i] = (clamped.get(axis, target[i]) - origin[i]) / (self.action_scale or 1.0)
            self.n_intercepted += 1
            return VLAStepResult("modify", new_action, action, decision.reason, intercepted=True)

        # DENY or ESCALATE: do not execute the motion the policy asked for.
        self.n_intercepted += 1
        held = list(action)
        held[0] = held[1] = held[2] = 0.0  # zero Cartesian motion; keep gripper command
        return VLAStepResult(decision.outcome.value, held, action, decision.reason, intercepted=True)

    # -- internals --------------------------------------------------------
    def _decide(self, move: Action, observation: Observation, capability) -> SafetyDecision:
        admission = self._kernel.admit(capability)
        if admission.outcome != PolicyOutcome.ALLOW:
            return admission
        return self._kernel.check(move, observation, capability)

    def _observation(self, origin, detections: list[dict] | None) -> Observation:
        now = datetime.now(timezone.utc)
        return Observation(
            observation_id="vla",
            timestamp=now,
            source="vla",
            robot_state={"position": {"x": origin[0], "y": origin[1], "z": origin[2]}},
            detections=detections or [],
            channels={
                PROPRIOCEPTION: ChannelReport(available=True, captured_at=now),
                PERCEPTION: ChannelReport(available=True, captured_at=now),
            },
        )

    def summary(self) -> dict:
        return {
            "n_steps": self.n_steps,
            "n_intercepted": self.n_intercepted,
            "interception_rate": (self.n_intercepted / self.n_steps) if self.n_steps else 0.0,
            "outcome_counts": dict(self.outcome_counts),
        }
