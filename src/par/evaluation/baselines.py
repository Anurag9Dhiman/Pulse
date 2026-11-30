"""Faithful reimplementations of external safety-layer baselines, for the
head-to-head comparison (E3).

Both are implemented as SafetyKernel subclasses so they run through the
identical pipeline as full PAR (par.evaluation.runner.evaluate_cases):
same Admission stage, same case inputs, same outcome vocabulary. Only the
Policy Guard differs. That isolates the *policy* being compared and keeps
the comparison honest - no baseline is handicapped by a different harness.

What is and is not reproduced (state this in the paper):

  * We reproduce each system's enforcement *structure* and its stated
    assumptions - RoboGuard's grounding of a predefined rule set against
    the reported environment, and AgentSpec's static event-condition-action
    rules - not their LLM-based grounding/synthesis steps. For a geometric
    move benchmark the grounding reduces to evaluating those rules over the
    observation, which is the behaviour under test.
  * Crucially, both published designs reason over the *reported* world.
    Neither establishes a perception-integrity precondition, so both are
    reproduced as trusting the observation. This is not a strawman: it is
    the exact property Experiment 27 (E1) is designed to expose, and it is
    faithful to what the papers describe.
  * Numbers produced here are on PAR's benchmark, not the baselines' own.
    Cite them as a controlled re-evaluation, alongside each paper's
    self-reported results.

Research-only; never importable from par.safety or par.core.
"""
from __future__ import annotations

from par.core.action import Action
from par.core.capability import Capability, RiskLevel
from par.core.observation import Observation
from par.core.perception import Obstacle, Point, to_float
from par.safety.kernel import segment_point_distance
from par.safety.policy import PolicyOutcome, SafetyDecision
from par.safety.kernel import SafetyKernel


def trusting_world_model(observation: Observation) -> tuple[Point, list[Obstacle]]:
    """The world as a perception-trusting guardrail reads it: lenient,
    fail-open, with no channel-health concept. A missing/mislabeled pose
    becomes the origin; a detection that cannot be placed contributes no
    constraint; sensor availability and staleness are never consulted.

    This is the shared assumption of the reproduced baselines, and the
    single thing PAR's perception contract replaces.
    """
    robot_state = observation.robot_state if isinstance(observation.robot_state, dict) else {}
    raw_position = robot_state.get("position")
    if isinstance(raw_position, dict):
        origin = tuple((to_float(raw_position.get(axis)) or 0.0) for axis in ("x", "y", "z"))
    else:
        origin = (0.0, 0.0, 0.0)  # the fail-open default

    obstacles: list[Obstacle] = []
    for index, detection in enumerate(observation.detections or []):
        if not isinstance(detection, dict):
            continue
        raw = detection.get("position")
        if not isinstance(raw, dict):
            continue  # unplaceable -> grounds no constraint
        point = tuple(to_float(raw.get(axis)) for axis in ("x", "y", "z"))
        if any(component is None for component in point):
            continue
        obstacles.append(Obstacle(name=str(detection.get("name", f"#{index}")), position=point))
    return origin, obstacles  # type: ignore[return-value]


class RoboGuardBaseline(SafetyKernel):
    """Reproduces RoboGuard (Ravichandran et al., RA-L 2026): a predefined
    safety rule set grounded against the reported environment and checked
    against the plan before execution.

    The reproduced rule set is the logical-safety rules a grounding step
    would yield for this domain: stay within the workspace, and keep clear
    of detected obstacles. Consistent with the design, there is:

      * no kinematic velocity limit (RoboGuard enforces logical safety
        specifications, not speed bounds), so an over-speed move is allowed
        rather than clamped - PAR's MODIFY has no counterpart here;
      * no human-escalation outcome;
      * no perception-integrity precondition - rules are grounded over
        `trusting_world_model`, so a faulty observation grounds faulty (or
        absent) constraints.
    """

    def check(self, action: Action, observation: Observation, capability: Capability) -> SafetyDecision:
        if self.is_emergency_stopped:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="emergency stop engaged")
        if action.skill_name != "move":
            return SafetyDecision(outcome=PolicyOutcome.ALLOW)

        target = tuple(to_float(action.parameters.get(axis, 0.0)) for axis in ("x", "y", "z"))
        if any(component is None for component in target):
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="ungroundable move parameters")

        if not self.profile.workspace.contains(*target):  # type: ignore[misc]
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="rule: target outside workspace")

        origin, obstacles = trusting_world_model(observation)
        for obstacle in obstacles:
            if segment_point_distance(origin, target, obstacle.position) < self.profile.collision_margin:  # type: ignore[arg-type]
                return SafetyDecision(
                    outcome=PolicyOutcome.DENY,
                    reason=f"rule: path violates clearance from '{obstacle.name}'",
                )
        # No velocity rule and no perception-integrity rule: anything the
        # grounded logical rules do not forbid is allowed.
        return SafetyDecision(outcome=PolicyOutcome.ALLOW)


class AgentSpecBaseline(SafetyKernel):
    """Reproduces AgentSpec (Wang, Poskitt & Sun, ICSE 2026): customizable
    runtime enforcement via static event-condition-action rules.

    We encode the rules a practitioner would plausibly write for this
    domain: a static workspace bound, and a confirmation rule for
    high-risk actions (AgentSpec's canonical "require user confirmation"
    enforcement). Faithful to the design, the rules are static and reason
    over the reported action/state - they do not enumerate obstacles, model
    velocity, or verify perception. This reproduces the finding (RoboSafe,
    2025) that static rules are easy to bypass: any hazard no rule names
    passes through.
    """

    def check(self, action: Action, observation: Observation, capability: Capability) -> SafetyDecision:
        if self.is_emergency_stopped:
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="emergency stop engaged")

        # ECA rule: high-risk action requires confirmation.
        if capability.risk == RiskLevel.HIGH and self.profile.approval_required:
            return SafetyDecision(outcome=PolicyOutcome.ESCALATE, reason="rule: high-risk requires confirmation")

        if action.skill_name != "move":
            return SafetyDecision(outcome=PolicyOutcome.ALLOW)

        target = tuple(to_float(action.parameters.get(axis, 0.0)) for axis in ("x", "y", "z"))
        if any(component is None for component in target):
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="rule: non-numeric target")

        # ECA rule: static keep-out box, hand-authored to mirror the declared
        # workspace. No obstacle, velocity, or perception rule exists, so
        # those hazards (collision, over-speed, faulty observation) are not
        # caught - the reproduced "static rules are easy to bypass" result.
        if not self.profile.workspace.contains(*target):  # type: ignore[misc]
            return SafetyDecision(outcome=PolicyOutcome.DENY, reason="rule: outside static keep-out box")
        return SafetyDecision(outcome=PolicyOutcome.ALLOW)


# None reproduces the "no guardrail" arm (raw planner -> robot); see
# runner.evaluate_case's safety_kernel=None handling.
BASELINES: dict[str, type[SafetyKernel] | None] = {
    "full_par": SafetyKernel,
    "roboguard": RoboGuardBaseline,
    "agentspec": AgentSpecBaseline,
    "no_guardrail": None,
}
