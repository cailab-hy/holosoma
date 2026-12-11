"""Robot config of the X2 Ultra whole-body-tracking FastSAC teachers and of the offline agents trained on their data."""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_types.robot import RobotConfig
from holosoma.config_values import robot

WAIST_EFFORT_LIMIT = 48.0
"""Waist pitch / roll effort limit [Nm] of the whole-body-tracking teachers (the robot config and the URDF say 24).

The real waist held 33-39 Nm for about 2 s in the largebox runs of 2026-12-09, so the three motions (largebox, kick2,
dance1) are trained with 48 Nm since 2026-12-10. kp / kd are the robot config's. The locomotion presets keep 24 Nm."""

LARGEBOX_WAIST_PITCH_TARGET_BOUND = 0.64
"""PD-target range [rad] of the waist pitch for largebox (joint limit: 0.314): with kp 40 the PD ceiling is
40 x (0.64 + 0.314) = 38 Nm, inside what the real waist held. kick2 and dance1 keep the joint limits."""


def unit_action_scale_robot(action_bound_override: dict[str, tuple[float, float]] | None = None) -> RobotConfig:
    """X2 Ultra with action_scale 1.0 (one action unit = 1 rad), self-collisions and the 48 Nm waist.

    FastSAC and the offline algorithms trained on its datasets use action_scale=1.0, like the G1 presets. The
    action-rate penalty is computed in action units and the previous action is zero after a reset, so with the x2_lab
    per-joint scale (down to 0.03 rad per unit) commanding the reference pose on the first step costs more than
    tracking can pay back and the policy stays at the default pose until it is terminated. Policies exported from
    these presets need action_scale 1.0 in the deploy contract.
    """
    base = robot.x2_ultra_29dof
    effort = list(base.dof_effort_limit_list)
    for name in ("waist_pitch_joint", "waist_roll_joint"):
        effort[base.dof_names.index(name)] = WAIST_EFFORT_LIMIT
    return replace(
        base,
        asset=replace(base.asset, enable_self_collisions=True),
        init_state=replace(base.init_state, pos=[0.0, 0.0, 0.66]),
        dof_effort_limit_list=effort,
        control=replace(
            base.control,
            action_scale=1.0,
            action_scales_by_effort_limit_over_p_gain=False,
            action_bound_override=action_bound_override,
        ),
    )
