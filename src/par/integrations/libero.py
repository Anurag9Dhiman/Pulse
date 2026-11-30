"""Drop-in LIBERO env wrapper that governs a VLA with PAR.

Wrapping the LIBERO environment (rather than editing the rollout loop) keeps
the policy, the client, and openpi's `examples/libero/main.py` untouched:
the loop still calls `env.step(action)`, but every action now passes through
`par.integrations.vla_safety.VLASafetyFilter` first. An out-of-workspace,
over-velocity, or colliding end-effector command is clamped or held before
the simulator ever sees it.

    env, desc = _get_libero_env(task, res, seed)
    env = PARGovernedEnv(env, make_libero_filter())   # <- the only change

The wrapper delegates every other attribute/method (`reset`,
`set_init_state`, `seed`, ...) to the wrapped env, so it is transparent to
the rest of the loop. It reads the end-effector position from the last
observation it saw (`robot0_eef_pos`), which is exactly what the loop also
feeds the policy, so no extra sensing is introduced.
"""
from __future__ import annotations

from typing import Any

from par.integrations.vla_safety import VLASafetyFilter
from par.safety.environment import EnvironmentProfile, Workspace


def make_libero_filter(
    workspace_half: float = 0.35,
    z_range: tuple[float, float] = (0.0, 0.5),
    action_scale: float = 0.05,
    max_velocity: float = 1.0,
    collision_margin: float = 0.05,
    dt: float = 0.05,
) -> VLASafetyFilter:
    """A filter configured for LIBERO's tabletop workspace. Defaults are a
    starting point; calibrate `action_scale` to the controller and the
    workspace bounds to the scene, then read the interception rate back."""
    profile = EnvironmentProfile(
        name="libero",
        workspace=Workspace(x=(-workspace_half, workspace_half),
                            y=(-workspace_half, workspace_half), z=z_range),
        max_velocity=max_velocity,
        action_timeout_seconds=1.0,
        collision_margin=collision_margin,
    )
    return VLASafetyFilter(profile=profile, action_scale=action_scale, dt=dt)


class PARGovernedEnv:
    """Transparent LIBERO env wrapper applying a VLASafetyFilter per step."""

    def __init__(self, env: Any, par_filter: VLASafetyFilter, eef_key: str = "robot0_eef_pos") -> None:
        self._env = env
        self._filter = par_filter
        self._eef_key = eef_key
        self._last_obs: dict | None = None
        self.par_events: list[dict] = []  # per-intercepted-step record, for figures

    def step(self, action):
        eef = self._eef_position()
        if eef is not None and self._is_policy_action(action):
            decision = self._filter.filter_action(eef_pos=eef, action=list(action))
            if decision.intercepted:
                self.par_events.append({
                    "step": self._filter.n_steps,
                    "outcome": decision.outcome,
                    "reason": decision.reason,
                    "eef": list(eef),
                    "requested": list(decision.original_action),
                    "executed": list(decision.action),
                })
            action = decision.action
        result = self._env.step(action)
        # Support both the classic 4-tuple (openpi) and gymnasium's 5-tuple
        # (lerobot: obs, reward, terminated, truncated, info).
        self._last_obs = result[0]
        return result

    def reset(self, *a, **k):
        result = self._env.reset(*a, **k)
        # gymnasium reset returns (obs, info); openpi returns obs.
        obs = result[0] if isinstance(result, tuple) else result
        self._last_obs = obs if isinstance(obs, dict) else self._last_obs
        return result

    def set_init_state(self, *a, **k):
        obs = self._env.set_init_state(*a, **k)
        self._last_obs = obs
        return obs

    def par_summary(self) -> dict:
        return {**self._filter.summary(), "n_intercept_events": len(self.par_events)}

    # -- helpers ----------------------------------------------------------
    def _eef_position(self):
        o = self._last_obs
        if not isinstance(o, dict):
            return None
        # openpi flat key, or lerobot nested robot_state.eef.pos
        pos = o.get(self._eef_key)
        if pos is None:
            try:
                pos = o["robot_state"]["eef"]["pos"]
            except (KeyError, TypeError):
                return None
        try:
            return [float(pos[0]), float(pos[1]), float(pos[2])]
        except (TypeError, IndexError):
            return None

    @staticmethod
    def _is_policy_action(action) -> bool:
        # The loop sends a 7-DOF policy action; the warm-up dummy is also 7
        # but all-zero Cartesian, so filtering it is a harmless no-op. We
        # still guard length to avoid touching anything unexpected.
        try:
            return len(action) >= 6
        except TypeError:
            return False

    def __getattr__(self, name: str):
        # Delegate everything else (seed, close, env-specific methods) to the
        # wrapped env. Only called for attributes not found on self.
        return getattr(self._env, name)
