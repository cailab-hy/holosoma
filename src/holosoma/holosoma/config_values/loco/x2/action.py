"""Action presets for the AgiBot X2 Ultra (29-DoF) robot.

The per-joint action scale comes from ``RobotControlConfig`` (``0.25 * effort_limit / kp``
via ``action_scales_by_effort_limit_over_p_gain``), which matches x2_lab's
``X2_TRACKING_ACTION_SCALE`` so policies transfer between the two stacks.
"""

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg

x2_ultra_29dof_joint_pos = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="holosoma.managers.action.terms.joint_control:JointPositionActionTerm",
            params={},
            scale=1.0,
            clip=None,
        ),
    }
)

__all__ = ["x2_ultra_29dof_joint_pos"]
