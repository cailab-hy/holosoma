"""Whole-body tracking command for LAFAN fight1_subject3 frames [5000, 5241] retargeted to the AgiBot X2 Ultra.

Same window as the G1 ``lafan_kick2`` task: a left-leg front kick, then a right-leg high kick, between calm standing
(405 frames @ 50 Hz). The clip carries X2-only edits: right-knee speed capped at 90% of its limit, the stance-foot
slide after the first kick shortened and the second kick lowered (0.82 -> 0.62 m); see data/robots/x2/README.md.
"""

from holosoma.config_types.command import (
    CommandManagerCfg,
    CommandTermCfg,
    MotionConfig,
    NoiseToInitialPoseConfig,
)

x2_ultra_29dof_wbt_lafan_kick2_motion = MotionConfig(
    motion_file="holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/fight1_subject3_frames_5000_5241_mj.npz",
    body_names_to_track=[
        "pelvis",
        "left_hip_roll_link",
        "left_knee_link",
        "left_ankle_roll_link",
        "right_hip_roll_link",
        "right_knee_link",
        "right_ankle_roll_link",
        "torso_link",
        "left_shoulder_roll_link",
        "left_elbow_link",
        "left_wrist_roll_link",
        "right_shoulder_roll_link",
        "right_elbow_link",
        "right_wrist_roll_link",
    ],
    body_name_ref=["torso_link"],
    ankle_body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
    wrist_body_names=["left_wrist_roll_link", "right_wrist_roll_link"],
    use_adaptive_timesteps_sampler=False,
    # Ease in from and back out to the default pose (2 s each), like the G1 kick2 task: both clip
    # ends are upright standing poses, so the body-position lerp of the append stays faithful.
    enable_default_pose_prepend=True,
    default_pose_prepend_duration_s=2.0,
    enable_default_pose_append=True,
    default_pose_append_duration_s=2.0,
    noise_to_initial_pose=NoiseToInitialPoseConfig(
        overall_noise_scale=1.0,
        dof_pos=0.1,
        root_pos=[0.05, 0.05, 0.01],
        root_rot=[0.1, 0.1, 0.2],
        root_lin_vel=[0.1, 0.1, 0.05],
        root_ang_vel=[0.1, 0.1, 0.1],
        object_pos=[0.05, 0.05, 0.0],
    ),
)

x2_ultra_29dof_wbt_lafan_kick2_command = CommandManagerCfg(
    params={},
    setup_terms={
        "motion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.wbt:MotionCommand",
            params={"motion_config": x2_ultra_29dof_wbt_lafan_kick2_motion},
        ),
    },
    reset_terms={
        "motion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.wbt:MotionCommand",
        )
    },
    step_terms={
        "motion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.wbt:MotionCommand",
        )
    },
)


__all__ = [
    "x2_ultra_29dof_wbt_lafan_kick2_command",
    "x2_ultra_29dof_wbt_lafan_kick2_motion",
]
