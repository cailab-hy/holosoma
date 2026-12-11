import math
from dataclasses import replace

from holosoma.config_types.robot import (
    RobotAssetConfig,
    RobotBridgeConfig,
    RobotConfig,
    RobotControlConfig,
    RobotInitState,
)

g1_29dof = RobotConfig(
    num_bodies=32,
    dof_obs_size=29,
    actions_dim=29,
    policy_obs_dim=-1,
    critic_obs_dim=-1,
    algo_obs_dim_dict={},
    key_bodies=["left_foot_contact_point", "right_foot_contact_point"],
    num_feet=2,
    foot_body_name="ankle_roll_link",
    foot_height_name="foot_contact_point",
    knee_name="knee_link",
    torso_name="torso_link",
    dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    upper_dof_names=[
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    upper_left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    upper_right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    lower_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ],
    has_torso=True,
    has_upper_body_dof=True,
    left_ankle_dof_names=["left_ankle_pitch_joint", "left_ankle_roll_joint"],
    right_ankle_dof_names=["right_ankle_pitch_joint", "right_ankle_roll_joint"],
    knee_dof_names=["left_knee_joint", "right_knee_joint"],
    hips_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
    ],
    dof_pos_lower_limit_list=[
        -2.5307,
        -0.5236,
        -2.7576,
        -0.087267,
        -0.87267,
        -0.2618,
        -2.5307,
        -2.9671,
        -2.7576,
        -0.087267,
        -0.87267,
        -0.2618,
        -2.618,
        -0.52,
        -0.52,
        -3.0892,
        -1.5882,
        -2.618,
        -1.0472,
        -1.972222054,
        -1.61443,
        -1.61443,
        -3.0892,
        -2.2515,
        -2.618,
        -1.0472,
        -1.972222054,
        -1.61443,
        -1.61443,
    ],
    dof_pos_upper_limit_list=[
        2.8798,
        2.9671,
        2.7576,
        2.8798,
        0.5236,
        0.2618,
        2.8798,
        0.5236,
        2.7576,
        2.8798,
        0.5236,
        0.2618,
        2.618,
        0.52,
        0.52,
        2.6704,
        2.2515,
        2.618,
        2.0944,
        1.972222054,
        1.61443,
        1.61443,
        2.6704,
        1.5882,
        2.618,
        2.0944,
        1.972222054,
        1.61443,
        1.61443,
    ],
    dof_vel_limit_list=[
        32.0,
        20.0,
        32.0,
        20.0,
        37.0,
        37.0,  # left leg (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
        32.0,
        20.0,
        32.0,
        20.0,
        37.0,
        37.0,  # right leg
        32.0,
        37.0,
        37.0,  # waist (yaw, roll, pitch)
        37.0,
        37.0,
        37.0,
        37.0,  # left arm (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow)
        37.0,
        22.0,
        22.0,  # left wrist (roll, pitch, yaw)
        37.0,
        37.0,
        37.0,
        37.0,  # right arm
        37.0,
        22.0,
        22.0,
    ],  # right wrist
    dof_effort_limit_list=[
        88.0,
        139.0,
        88.0,
        139.0,
        50.0,
        50.0,  # left leg (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
        88.0,
        139.0,
        88.0,
        139.0,
        50.0,
        50.0,  # right leg
        88.0,
        50.0,
        50.0,  # waist (yaw, roll, pitch)
        25.0,
        25.0,
        25.0,
        25.0,  # left arm (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow)
        25.0,
        5.0,
        5.0,  # left wrist (roll, pitch, yaw)
        25.0,
        25.0,
        25.0,
        25.0,  # right arm
        25.0,
        5.0,
        5.0,
    ],  # right wrist
    dof_armature_list=[
        0.010177520,
        0.025101925,
        0.010177520,
        0.025101925,
        0.007219450,
        0.007219450,  # left leg
        0.010177520,
        0.025101925,
        0.010177520,
        0.025101925,
        0.007219450,
        0.007219450,  # right leg
        0.010177520,
        0.007219450,
        0.007219450,  # waist
        0.003609725,
        0.003609725,
        0.003609725,
        0.003609725,  # left arm
        0.003609725,
        0.00425,
        0.00425,  # left wrist
        0.003609725,
        0.003609725,
        0.003609725,
        0.003609725,  # right arm
        0.003609725,
        0.00425,
        0.00425,
    ],  # right wrist
    dof_joint_friction_list=[
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    body_names=[
        "pelvis",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_foot_contact_point",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_foot_contact_point",
        "waist_yaw_link",
        "waist_roll_link",
        "torso_link",
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_roll_link",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
    ],
    terminate_after_contacts_on=["pelvis", "shoulder", "hip"],
    penalize_contacts_on=["pelvis", "shoulder", "hip"],
    init_state=RobotInitState(
        pos=[0.0, 0.0, 0.8],  # x,y,z [m]
        rot=[0.0, 0.0, 0.0, 1.0],  # x,y,z,w [quat]
        lin_vel=[0.0, 0.0, 0.0],  # x,y,z [m/s]
        ang_vel=[0.0, 0.0, 0.0],  # x,y,z [rad/s]
        default_joint_angles={
            "left_hip_pitch_joint": -0.312,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.669,
            "left_ankle_pitch_joint": -0.363,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.312,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.669,
            "right_ankle_pitch_joint": -0.363,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.6,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.6,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
    ),
    randomize_link_body_names=[
        "pelvis",
        "left_hip_yaw_link",
        "left_hip_roll_link",
        "left_hip_pitch_link",
        "left_knee_link",
        "right_hip_yaw_link",
        "right_hip_roll_link",
        "right_hip_pitch_link",
        "right_knee_link",
    ],
    waist_dof_names=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    waist_yaw_dof_name="waist_yaw_joint",
    waist_roll_dof_name="waist_roll_joint",
    waist_pitch_dof_name="waist_pitch_joint",
    arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
    symmetry_joint_names={
        # Lower body joints
        "left_hip_pitch_joint": "right_hip_pitch_joint",
        "left_hip_roll_joint": "right_hip_roll_joint",
        "left_hip_yaw_joint": "right_hip_yaw_joint",
        "left_knee_joint": "right_knee_joint",
        "left_ankle_pitch_joint": "right_ankle_pitch_joint",
        "left_ankle_roll_joint": "right_ankle_roll_joint",
        "right_hip_pitch_joint": "left_hip_pitch_joint",
        "right_hip_roll_joint": "left_hip_roll_joint",
        "right_hip_yaw_joint": "left_hip_yaw_joint",
        "right_knee_joint": "left_knee_joint",
        "right_ankle_pitch_joint": "left_ankle_pitch_joint",
        "right_ankle_roll_joint": "left_ankle_roll_joint",
        # Upper body joints
        "left_shoulder_pitch_joint": "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint": "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint": "right_shoulder_yaw_joint",
        "left_elbow_joint": "right_elbow_joint",
        "left_wrist_roll_joint": "right_wrist_roll_joint",
        "left_wrist_pitch_joint": "right_wrist_pitch_joint",
        "left_wrist_yaw_joint": "right_wrist_yaw_joint",
        "right_shoulder_pitch_joint": "left_shoulder_pitch_joint",
        "right_shoulder_roll_joint": "left_shoulder_roll_joint",
        "right_shoulder_yaw_joint": "left_shoulder_yaw_joint",
        "right_elbow_joint": "left_elbow_joint",
        "right_wrist_roll_joint": "left_wrist_roll_joint",
        "right_wrist_pitch_joint": "left_wrist_pitch_joint",
        "right_wrist_yaw_joint": "left_wrist_yaw_joint",
        # Central joints (map to themselves)
        "waist_yaw_joint": "waist_yaw_joint",
        "waist_roll_joint": "waist_roll_joint",
        "waist_pitch_joint": "waist_pitch_joint",
    },
    flip_sign_joint_names=[
        # Hip roll and yaw joints
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        # Ankle roll joints
        "left_ankle_roll_joint",
        "right_ankle_roll_joint",
        # Waist roll and yaw joints
        "waist_roll_joint",
        "waist_yaw_joint",
        # Shoulder roll and yaw joints
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        # Wrist roll and yaw joints
        "left_wrist_roll_joint",
        "left_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "right_wrist_yaw_joint",
    ],
    apply_dof_armature_in_isaacgym=True,
    contact_pairs_multiplier=16,
    control=RobotControlConfig(
        control_type="P",
        stiffness={
            "hip_yaw": 40.179238471,  # STIFFNESS_7520_14
            "hip_roll": 99.098427777,  # STIFFNESS_7520_22
            "hip_pitch": 40.179238471,  # STIFFNESS_7520_14
            "knee": 99.098427777,  # STIFFNESS_7520_22
            "ankle_pitch": 28.501246196,  # 2*STIFFNESS_5020
            "ankle_roll": 28.501246196,  # 2*STIFFNESS_5020
            "waist_yaw": 40.179238471,  # STIFFNESS_7520_14
            "waist_roll": 28.501246196,  # 2*STIFFNESS_5020
            "waist_pitch": 28.501246196,  # 2*STIFFNESS_5020
            "shoulder_pitch": 14.250623098,  # STIFFNESS_5020
            "shoulder_roll": 14.250623098,  # STIFFNESS_5020
            "shoulder_yaw": 14.250623098,  # STIFFNESS_5020
            "elbow": 14.250623098,  # STIFFNESS_5020
            "wrist_roll": 14.250623098,  # STIFFNESS_5020
            "wrist_pitch": 16.778327481,  # STIFFNESS_4010
            "wrist_yaw": 16.778327481,  # STIFFNESS_4010
        },
        damping={
            "hip_yaw": 2.557889765,  # DAMPING_7520_14
            "hip_roll": 6.308801854,  # DAMPING_7520_22
            "hip_pitch": 2.557889765,  # DAMPING_7520_14
            "knee": 6.308801854,  # DAMPING_7520_22
            "ankle_pitch": 1.814445687,  # 2*DAMPING_5020
            "ankle_roll": 1.814445687,  # 2*DAMPING_5020
            "waist_yaw": 2.557889765,  # DAMPING_7520_14
            "waist_roll": 1.814445687,  # 2*DAMPING_5020
            "waist_pitch": 1.814445687,  # 2*DAMPING_5020
            "shoulder_pitch": 0.907222843,  # DAMPING_5020
            "shoulder_roll": 0.907222843,  # DAMPING_5020
            "shoulder_yaw": 0.907222843,  # DAMPING_5020
            "elbow": 0.907222843,  # DAMPING_5020
            "wrist_roll": 0.907222843,  # DAMPING_5020
            "wrist_pitch": 1.068141502,  # DAMPING_4010
            "wrist_yaw": 1.068141502,  # DAMPING_4010
        },
        action_scale=0.25,  # 0.25 for locomotion, 1.0 for whole body tracking
        action_clip_value=100.0,
        clip_actions=True,
        clip_torques=True,
    ),
    asset=RobotAssetConfig(
        asset_root="@holosoma/data/robots",
        collapse_fixed_joints=True,
        replace_cylinder_with_capsule=True,
        flip_visual_attachments=False,
        armature=0.001,
        thickness=0.01,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        angular_damping=0.0,
        linear_damping=0.0,
        urdf_file="g1/g1_29dof.urdf",
        usd_file=None,
        xml_file="g1/g1_29dof.xml",
        robot_type="g1_29dof",
        enable_self_collisions=False,
        default_dof_drive_mode=3,
        fix_base_link=False,
    ),
    bridge=RobotBridgeConfig(
        sdk_type="unitree",
        motor_type="serial",
    ),
)

t1_29dof_waist_wrist = RobotConfig(
    num_bodies=32,
    dof_obs_size=29,
    actions_dim=29,
    policy_obs_dim=-1,
    critic_obs_dim=-1,
    algo_obs_dim_dict={},
    key_bodies=["left_foot_contact_point", "right_foot_contact_point"],
    num_feet=2,
    foot_body_name="foot_link",
    foot_height_name="foot_contact_point",
    knee_name="Shank",
    torso_name="Trunk",
    dof_names=[
        "AAHead_yaw",
        "Head_pitch",
        "Left_Shoulder_Pitch",
        "Left_Shoulder_Roll",
        "Left_Elbow_Pitch",
        "Left_Elbow_Yaw",
        "Left_Wrist_Pitch",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
        "Right_Wrist_Pitch",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
        "Waist",
        "Left_Hip_Pitch",
        "Left_Hip_Roll",
        "Left_Hip_Yaw",
        "Left_Knee_Pitch",
        "Left_Ankle_Pitch",
        "Left_Ankle_Roll",
        "Right_Hip_Pitch",
        "Right_Hip_Roll",
        "Right_Hip_Yaw",
        "Right_Knee_Pitch",
        "Right_Ankle_Pitch",
        "Right_Ankle_Roll",
    ],
    upper_dof_names=[
        "AAHead_yaw",
        "Head_pitch",
        "Left_Shoulder_Pitch",
        "Left_Shoulder_Roll",
        "Left_Elbow_Pitch",
        "Left_Elbow_Yaw",
        "Left_Wrist_Pitch",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
        "Right_Wrist_Pitch",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
    ],
    upper_left_arm_dof_names=[
        "Left_Shoulder_Pitch",
        "Left_Shoulder_Roll",
        "Left_Elbow_Pitch",
        "Left_Elbow_Yaw",
        "Left_Wrist_Pitch",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
    ],
    upper_right_arm_dof_names=[
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
        "Right_Wrist_Pitch",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
    ],
    lower_dof_names=[
        "Waist",
        "Left_Hip_Pitch",
        "Left_Hip_Roll",
        "Left_Hip_Yaw",
        "Left_Knee_Pitch",
        "Left_Ankle_Pitch",
        "Left_Ankle_Roll",
        "Right_Hip_Pitch",
        "Right_Hip_Roll",
        "Right_Hip_Yaw",
        "Right_Knee_Pitch",
        "Right_Ankle_Pitch",
        "Right_Ankle_Roll",
    ],
    has_torso=True,
    has_upper_body_dof=True,
    left_ankle_dof_names=["Left_Ankle_Pitch", "Left_Ankle_Roll"],
    right_ankle_dof_names=["Right_Ankle_Pitch", "Right_Ankle_Roll"],
    knee_dof_names=["Left_Knee_Pitch", "Right_Knee_Pitch"],
    hips_dof_names=[
        "Left_Hip_Pitch",
        "Left_Hip_Roll",
        "Left_Hip_Yaw",
        "Right_Hip_Pitch",
        "Right_Hip_Roll",
        "Right_Hip_Yaw",
    ],
    dof_pos_lower_limit_list=[
        -1.57,
        -0.35,
        -3.31,
        -1.74,
        -2.27,
        -2.27,
        -2.27,
        -2.27,
        -2.27,
        -3.31,
        -1.57,
        -2.27,
        -2.27,
        -2.27,
        -2.27,
        -2.27,
        -1.57,
        -1.8,
        -0.3,
        -1,
        0,
        -0.87,
        -0.44,
        -1.8,
        -1.57,
        -1,
        0,
        -0.87,
        -0.44,
    ],
    dof_pos_upper_limit_list=[
        1.57,
        1.22,
        1.22,
        1.57,
        2.27,
        2.27,
        2.27,
        2.27,
        2.27,
        1.22,
        1.74,
        2.27,
        2.27,
        2.27,
        2.27,
        2.27,
        1.57,
        1.57,
        1.57,
        1,
        2.34,
        0.35,
        0.44,
        1.57,
        0.3,
        1,
        2.34,
        0.35,
        0.44,
    ],
    dof_vel_limit_list=[
        12.56,
        12.56,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        18.84,
        10.88,
        12.5,
        10.9,
        10.9,
        11.7,
        18.8,
        12.4,
        12.5,
        10.9,
        10.9,
        11.7,
        18.8,
        12.4,
    ],
    dof_effort_limit_list=[
        7,
        7,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        18,
        30,
        45,
        30,
        30,
        60,
        12,
        12,
        45,
        30,
        30,
        60,
        12,
        12,
    ],
    dof_armature_list=[
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
        0.03,
    ],
    dof_joint_friction_list=[
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
    ],
    body_names=[
        "Trunk",
        "H1",
        "H2",
        "AL1",
        "AL2",
        "AL3",
        "AL4",
        "AL5",
        "AL6",
        "left_hand_link",
        "AR1",
        "AR2",
        "AR3",
        "AR4",
        "AR5",
        "AR6",
        "right_hand_link",
        "Waist",
        "Hip_Pitch_Left",
        "Hip_Roll_Left",
        "Hip_Yaw_Left",
        "Shank_Left",
        "Ankle_Cross_Left",
        "left_foot_link",
        "left_foot_contact_point",
        "Hip_Pitch_Right",
        "Hip_Roll_Right",
        "Hip_Yaw_Right",
        "Shank_Right",
        "Ankle_Cross_Right",
        "right_foot_link",
        "right_foot_contact_point",
    ],
    terminate_after_contacts_on=["Waist", "Shoulder", "Hip", "Trunk", "Head"],
    penalize_contacts_on=["Trunk", "H1", "H2", "AL", "AR", "Waist", "Hip", "Shank", "Ankle"],
    init_state=RobotInitState(
        pos=[0.0, 0.0, 0.68],  # x,y,z [m]
        rot=[0.0, 0.0, 0.0, 1.0],  # x,y,z,w [quat]
        lin_vel=[0.0, 0.0, 0.0],  # x,y,z [m/s]
        ang_vel=[0.0, 0.0, 0.0],  # x,y,z [rad/s]
        default_joint_angles={
            "AAHead_yaw": 0.0,
            "Head_pitch": 0.0,
            "Left_Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.35,
            "Left_Elbow_Pitch": 0.0,
            "Left_Elbow_Yaw": -0.5,
            "Left_Wrist_Pitch": 0.0,
            "Left_Wrist_Yaw": 0.0,
            "Left_Hand_Roll": 0.0,
            "Right_Shoulder_Pitch": 0.2,
            "Right_Shoulder_Roll": 1.35,
            "Right_Elbow_Pitch": 0.0,
            "Right_Elbow_Yaw": 0.5,
            "Right_Wrist_Pitch": 0.0,
            "Right_Wrist_Yaw": 0.0,
            "Right_Hand_Roll": 0.0,
            "Waist": 0.0,
            "Left_Hip_Pitch": -0.2,
            "Left_Hip_Roll": 0.0,
            "Left_Hip_Yaw": 0.0,
            "Left_Knee_Pitch": 0.4,
            "Left_Ankle_Pitch": -0.25,
            "Left_Ankle_Roll": 0.0,
            "Right_Hip_Pitch": -0.2,
            "Right_Hip_Roll": 0.0,
            "Right_Hip_Yaw": 0.0,
            "Right_Knee_Pitch": 0.4,
            "Right_Ankle_Pitch": -0.25,
            "Right_Ankle_Roll": 0.0,
        },
    ),
    randomize_link_body_names=[
        "Trunk",
        "Hip_Pitch_Left",
        "Hip_Roll_Left",
        "Hip_Yaw_Left",
        "Shank_Left",
        "Ankle_Cross_Left",
        "left_foot_link",
        "Hip_Pitch_Right",
        "Hip_Roll_Right",
        "Hip_Yaw_Right",
        "Shank_Right",
        "Ankle_Cross_Right",
        "right_foot_link",
    ],
    waist_dof_names=["Waist"],
    waist_yaw_dof_name="Waist",
    waist_roll_dof_name=None,
    waist_pitch_dof_name=None,
    arm_dof_names=[
        "Left_Shoulder_Pitch",
        "Left_Shoulder_Roll",
        "Left_Elbow_Pitch",
        "Left_Elbow_Yaw",
        "Left_Wrist_Pitch",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
        "Right_Wrist_Pitch",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
    ],
    left_arm_dof_names=[
        "Left_Shoulder_Pitch",
        "Left_Shoulder_Roll",
        "Left_Elbow_Pitch",
        "Left_Elbow_Yaw",
        "Left_Wrist_Pitch",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
    ],
    right_arm_dof_names=[
        "Right_Shoulder_Pitch",
        "Right_Shoulder_Roll",
        "Right_Elbow_Pitch",
        "Right_Elbow_Yaw",
        "Right_Wrist_Pitch",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
    ],
    symmetry_joint_names={
        "AAHead_yaw": "AAHead_yaw",
        "Head_pitch": "Head_pitch",
        "Left_Shoulder_Pitch": "Right_Shoulder_Pitch",
        "Left_Shoulder_Roll": "Right_Shoulder_Roll",
        "Left_Elbow_Pitch": "Right_Elbow_Pitch",
        "Left_Elbow_Yaw": "Right_Elbow_Yaw",
        "Left_Wrist_Pitch": "Right_Wrist_Pitch",
        "Left_Wrist_Yaw": "Right_Wrist_Yaw",
        "Left_Hand_Roll": "Right_Hand_Roll",
        "Right_Shoulder_Pitch": "Left_Shoulder_Pitch",
        "Right_Shoulder_Roll": "Left_Shoulder_Roll",
        "Right_Elbow_Pitch": "Left_Elbow_Pitch",
        "Right_Elbow_Yaw": "Left_Elbow_Yaw",
        "Right_Wrist_Pitch": "Left_Wrist_Pitch",
        "Right_Wrist_Yaw": "Left_Wrist_Yaw",
        "Right_Hand_Roll": "Left_Hand_Roll",
        "Waist": "Waist",
        "Left_Hip_Pitch": "Right_Hip_Pitch",
        "Left_Hip_Roll": "Right_Hip_Roll",
        "Left_Hip_Yaw": "Right_Hip_Yaw",
        "Left_Knee_Pitch": "Right_Knee_Pitch",
        "Left_Ankle_Pitch": "Right_Ankle_Pitch",
        "Left_Ankle_Roll": "Right_Ankle_Roll",
        "Right_Hip_Pitch": "Left_Hip_Pitch",
        "Right_Hip_Roll": "Left_Hip_Roll",
        "Right_Hip_Yaw": "Left_Hip_Yaw",
        "Right_Knee_Pitch": "Left_Knee_Pitch",
        "Right_Ankle_Pitch": "Left_Ankle_Pitch",
        "Right_Ankle_Roll": "Left_Ankle_Roll",
    },
    flip_sign_joint_names=[
        "AAHead_yaw",
        "Left_Shoulder_Roll",
        "Left_Elbow_Yaw",
        "Left_Wrist_Yaw",
        "Left_Hand_Roll",
        "Right_Shoulder_Roll",
        "Right_Elbow_Yaw",
        "Right_Wrist_Yaw",
        "Right_Hand_Roll",
        "Waist",
        "Left_Hip_Roll",
        "Left_Hip_Yaw",
        "Left_Ankle_Roll",
        "Right_Hip_Roll",
        "Right_Hip_Yaw",
        "Right_Ankle_Roll",
    ],
    contact_pairs_multiplier=16,
    control=RobotControlConfig(
        control_type="P",
        stiffness={
            "Head_yaw": 5,
            "Head_pitch": 5,
            "Hip_Yaw": 200,
            "Hip_Roll": 200,
            "Hip_Pitch": 200,
            "Knee": 200,
            "Ankle_Pitch": 50,
            "Ankle_Roll": 50,
            "Waist": 200,
            "Shoulder_Pitch": 20,
            "Shoulder_Roll": 20,
            "Elbow_Pitch": 20,
            "Elbow_Yaw": 20,
            "Wrist_Pitch": 20,
            "Wrist_Yaw": 20,
            "Hand_Roll": 20,
        },
        damping={
            "Head_yaw": 0.5,
            "Head_pitch": 0.5,
            "Hip_Yaw": 5,
            "Hip_Roll": 5,
            "Hip_Pitch": 5,
            "Knee": 5,
            "Ankle_Pitch": 3,
            "Ankle_Roll": 3,
            "Waist": 5,
            "Shoulder_Pitch": 0.5,
            "Shoulder_Roll": 0.5,
            "Elbow_Pitch": 0.5,
            "Elbow_Yaw": 0.5,
            "Wrist_Pitch": 0.5,
            "Wrist_Yaw": 0.5,
            "Hand_Roll": 0.5,
        },
        action_scale=0.25,
        action_clip_value=100.0,
        clip_actions=True,
        clip_torques=True,
    ),
    asset=RobotAssetConfig(
        asset_root="@holosoma/data/robots",
        collapse_fixed_joints=True,
        replace_cylinder_with_capsule=True,
        flip_visual_attachments=False,
        armature=0.001,
        thickness=0.01,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        angular_damping=0.0,
        linear_damping=0.0,
        urdf_file="t1/t1_29dof.urdf",
        usd_file=None,
        xml_file="t1/t1_29dof.xml",
        robot_type="t1_29dof",
        enable_self_collisions=False,
        default_dof_drive_mode=3,
        density=0.001,
        fix_base_link=False,
    ),
    bridge=RobotBridgeConfig(
        sdk_type="booster",
        motor_type="serial",
    ),
    knee_joint_min_threshold=0.35,
)

g1_29dof_w_object = replace(
    g1_29dof,
    asset=replace(
        g1_29dof.asset,
        urdf_file="g1/main_mesh_collision_halfspherehand.urdf",
    ),
    control=replace(
        g1_29dof.control,
        action_scales_by_effort_limit_over_p_gain=True,
        action_scale=0.25,
    ),
)

# ---------------------------------------------------------------------------
# AI Sapiens K1 Rev.1 (ROBOTIS), 23 DoF: 6 per leg, 1 waist yaw, 5 per arm.
# Joint order follows the URDF/MJCF (src/holosoma/holosoma/data/robots/k1) and
# omni-k1 / cyclo_lab retargeting output.
#
# Actuators: QC080-240-R020-RE (hips, knees, ankle pitch, waist) and
# QC060-200-R020-RE (ankle roll, arms). PD gains follow cyclo_lab's inertia-tuned
# K1 config: kp = armature * w_n^2, kd = 2 * zeta * armature * w_n with
# w_n = 2*pi*10 rad/s and zeta = 2.
# ---------------------------------------------------------------------------
_K1_NATURAL_FREQ = 10.0 * 2.0 * math.pi
_K1_DAMPING_RATIO = 2.0
_K1_ARMATURE_QC060 = 0.00564892
_K1_ARMATURE_QC080 = 0.01936542
_K1_EFFORT_QC060 = 47.277
_K1_EFFORT_QC080 = 96.864
_K1_VEL_QC060 = 200.0 * 2.0 * math.pi / 60.0  # 20.94 rad/s
_K1_VEL_QC080 = 110.0 * 2.0 * math.pi / 60.0  # 11.52 rad/s
_K1_STIFFNESS_QC060 = _K1_ARMATURE_QC060 * _K1_NATURAL_FREQ**2  # ~22.3
_K1_STIFFNESS_QC080 = _K1_ARMATURE_QC080 * _K1_NATURAL_FREQ**2  # ~76.5
_K1_DAMPING_QC060 = 2.0 * _K1_DAMPING_RATIO * _K1_ARMATURE_QC060 * _K1_NATURAL_FREQ  # ~1.42
_K1_DAMPING_QC080 = 2.0 * _K1_DAMPING_RATIO * _K1_ARMATURE_QC080 * _K1_NATURAL_FREQ  # ~4.87

# Per-joint motor class in dof order: leg = [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
_K1_LEG_MOTORS = ["qc080"] * 5 + ["qc060"]
_K1_ARM_MOTORS = ["qc060"] * 5
_K1_MOTORS = _K1_LEG_MOTORS + _K1_LEG_MOTORS + ["qc080"] + _K1_ARM_MOTORS + _K1_ARM_MOTORS


def _k1_per_motor(qc060: float, qc080: float):
    return [qc060 if motor == "qc060" else qc080 for motor in _K1_MOTORS]


k1_23dof = RobotConfig(
    num_bodies=26,
    dof_obs_size=23,
    actions_dim=23,
    policy_obs_dim=-1,
    critic_obs_dim=-1,
    algo_obs_dim_dict={},
    key_bodies=["left_foot_contact_point", "right_foot_contact_point"],
    num_feet=2,
    foot_body_name="ankle_roll_link",
    foot_height_name="foot_contact_point",
    knee_name="knee_link",
    torso_name="torso_link",
    dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
    upper_dof_names=[
        "waist_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
    upper_left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
    ],
    upper_right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
    lower_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ],
    has_torso=True,
    has_upper_body_dof=True,
    left_ankle_dof_names=["left_ankle_pitch_joint", "left_ankle_roll_joint"],
    right_ankle_dof_names=["right_ankle_pitch_joint", "right_ankle_roll_joint"],
    knee_dof_names=["left_knee_joint", "right_knee_joint"],
    hips_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
    ],
    # Joint limits from k1.urdf (ai_sapiens_description).
    dof_pos_lower_limit_list=[
        -2.4435,  # left_hip_pitch
        -0.6109,  # left_hip_roll
        -3.1416,  # left_hip_yaw
        0.0,  # left_knee
        -0.7854,  # left_ankle_pitch
        -0.5236,  # left_ankle_roll
        -2.4435,  # right_hip_pitch
        -2.5307,  # right_hip_roll
        -3.1416,  # right_hip_yaw
        0.0,  # right_knee
        -0.7854,  # right_ankle_pitch
        -0.5236,  # right_ankle_roll
        -6.2832,  # waist_yaw
        -3.1416,  # left_shoulder_pitch
        0.0,  # left_shoulder_roll
        -3.1416,  # left_shoulder_yaw
        -0.7854,  # left_elbow
        -3.1416,  # left_wrist_roll
        -3.1416,  # right_shoulder_pitch
        -3.1416,  # right_shoulder_roll
        -3.1416,  # right_shoulder_yaw
        -0.7854,  # right_elbow
        -3.1416,  # right_wrist_roll
    ],
    dof_pos_upper_limit_list=[
        2.4435,  # left_hip_pitch
        2.5307,  # left_hip_roll
        3.1416,  # left_hip_yaw
        2.3562,  # left_knee
        0.7854,  # left_ankle_pitch
        0.5236,  # left_ankle_roll
        2.4435,  # right_hip_pitch
        0.6109,  # right_hip_roll
        3.1416,  # right_hip_yaw
        2.3562,  # right_knee
        0.7854,  # right_ankle_pitch
        0.5236,  # right_ankle_roll
        6.2832,  # waist_yaw
        3.1416,  # left_shoulder_pitch
        3.1416,  # left_shoulder_roll
        3.1416,  # left_shoulder_yaw
        2.1817,  # left_elbow
        3.1416,  # left_wrist_roll
        3.1416,  # right_shoulder_pitch
        0.0,  # right_shoulder_roll
        3.1416,  # right_shoulder_yaw
        2.1817,  # right_elbow
        3.1416,  # right_wrist_roll
    ],
    dof_vel_limit_list=_k1_per_motor(_K1_VEL_QC060, _K1_VEL_QC080),
    dof_effort_limit_list=_k1_per_motor(_K1_EFFORT_QC060, _K1_EFFORT_QC080),
    dof_armature_list=_k1_per_motor(_K1_ARMATURE_QC060, _K1_ARMATURE_QC080),
    dof_joint_friction_list=[0.0] * 23,
    # Depth-first order of the URDF tree with fixed joints collapsed (head_link merges
    # into torso_link); the foot contact points are kept via dont_collapse="true".
    body_names=[
        "pelvis",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_foot_contact_point",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_foot_contact_point",
        "torso_link",
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_roll_rubber_hand",
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_roll_rubber_hand",
    ],
    terminate_after_contacts_on=["pelvis", "torso", "shoulder", "hip"],
    penalize_contacts_on=["pelvis", "torso", "shoulder", "hip"],
    init_state=RobotInitState(
        pos=[0.0, 0.0, 0.764],  # x,y,z [m]
        rot=[0.0, 0.0, 0.0, 1.0],  # x,y,z,w [quat]
        lin_vel=[0.0, 0.0, 0.0],  # x,y,z [m/s]
        ang_vel=[0.0, 0.0, 0.0],  # x,y,z [rad/s]
        # Same standing pose as cyclo_lab's K1_REV1_INERTIA_TUNED_CFG.
        default_joint_angles={
            "left_hip_pitch_joint": -0.3,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.63,
            "left_ankle_pitch_joint": -0.33,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.3,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.63,
            "right_ankle_pitch_joint": -0.33,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.6,
            "left_wrist_roll_joint": 0.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.6,
            "right_wrist_roll_joint": 0.0,
        },
    ),
    randomize_link_body_names=[
        "pelvis",
        "torso_link",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
    ],
    waist_dof_names=["waist_yaw_joint"],
    waist_yaw_dof_name="waist_yaw_joint",
    waist_roll_dof_name=None,
    waist_pitch_dof_name=None,
    arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
    left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
    ],
    right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
    ],
    symmetry_joint_names={
        "left_hip_pitch_joint": "right_hip_pitch_joint",
        "left_hip_roll_joint": "right_hip_roll_joint",
        "left_hip_yaw_joint": "right_hip_yaw_joint",
        "left_knee_joint": "right_knee_joint",
        "left_ankle_pitch_joint": "right_ankle_pitch_joint",
        "left_ankle_roll_joint": "right_ankle_roll_joint",
        "right_hip_pitch_joint": "left_hip_pitch_joint",
        "right_hip_roll_joint": "left_hip_roll_joint",
        "right_hip_yaw_joint": "left_hip_yaw_joint",
        "right_knee_joint": "left_knee_joint",
        "right_ankle_pitch_joint": "left_ankle_pitch_joint",
        "right_ankle_roll_joint": "left_ankle_roll_joint",
        "waist_yaw_joint": "waist_yaw_joint",
        "left_shoulder_pitch_joint": "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint": "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint": "right_shoulder_yaw_joint",
        "left_elbow_joint": "right_elbow_joint",
        "left_wrist_roll_joint": "right_wrist_roll_joint",
        "right_shoulder_pitch_joint": "left_shoulder_pitch_joint",
        "right_shoulder_roll_joint": "left_shoulder_roll_joint",
        "right_shoulder_yaw_joint": "left_shoulder_yaw_joint",
        "right_elbow_joint": "left_elbow_joint",
        "right_wrist_roll_joint": "left_wrist_roll_joint",
    },
    flip_sign_joint_names=[
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "left_ankle_roll_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "left_wrist_roll_joint",
        "right_wrist_roll_joint",
    ],
    apply_dof_armature_in_isaacgym=True,
    contact_pairs_multiplier=16,
    control=RobotControlConfig(
        control_type="P",
        # Keys are matched as substrings of the dof name (without "_joint").
        stiffness={
            "hip_pitch": _K1_STIFFNESS_QC080,
            "hip_roll": _K1_STIFFNESS_QC080,
            "hip_yaw": _K1_STIFFNESS_QC080,
            "knee": _K1_STIFFNESS_QC080,
            "ankle_pitch": _K1_STIFFNESS_QC080,
            "ankle_roll": _K1_STIFFNESS_QC060,
            "waist_yaw": _K1_STIFFNESS_QC080,
            "shoulder_pitch": _K1_STIFFNESS_QC060,
            "shoulder_roll": _K1_STIFFNESS_QC060,
            "shoulder_yaw": _K1_STIFFNESS_QC060,
            "elbow": _K1_STIFFNESS_QC060,
            "wrist_roll": _K1_STIFFNESS_QC060,
        },
        damping={
            "hip_pitch": _K1_DAMPING_QC080,
            "hip_roll": _K1_DAMPING_QC080,
            "hip_yaw": _K1_DAMPING_QC080,
            "knee": _K1_DAMPING_QC080,
            "ankle_pitch": _K1_DAMPING_QC080,
            "ankle_roll": _K1_DAMPING_QC060,
            "waist_yaw": _K1_DAMPING_QC080,
            "shoulder_pitch": _K1_DAMPING_QC060,
            "shoulder_roll": _K1_DAMPING_QC060,
            "shoulder_yaw": _K1_DAMPING_QC060,
            "elbow": _K1_DAMPING_QC060,
            "wrist_roll": _K1_DAMPING_QC060,
        },
        # Per-joint scale = 0.25 * effort_limit / kp, identical to cyclo_lab's
        # K1_REV1_INERTIA_TUNED_ACTION_SCALE so policies transfer between the two stacks.
        action_scale=0.25,
        action_scales_by_effort_limit_over_p_gain=True,
        action_clip_value=100.0,
        clip_actions=True,
        clip_torques=True,
    ),
    asset=RobotAssetConfig(
        asset_root="@holosoma/data/robots",
        collapse_fixed_joints=True,
        replace_cylinder_with_capsule=True,
        flip_visual_attachments=False,
        armature=0.001,
        thickness=0.01,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        angular_damping=0.0,
        linear_damping=0.0,
        urdf_file="k1/k1_23dof.urdf",
        usd_file=None,
        xml_file="k1/k1_23dof.xml",
        robot_type="k1_23dof",
        enable_self_collisions=True,
        default_dof_drive_mode=3,
        fix_base_link=False,
    ),
    bridge=RobotBridgeConfig(
        # No holosoma bridge/SDK adapter exists for K1 yet; real-robot deployment goes
        # through cyclo_lab (or a future holosoma_inference "k1" SDK interface).
        sdk_type="k1",
        motor_type="serial",
    ),
    knee_joint_min_threshold=0.2,
)

# ---------------------------------------------------------------------------
# AgiBot X2 Ultra, 29 DoF: 6 per leg, 3 waist (yaw, pitch, roll), 7 per arm.
# The two head joints of the 31-DoF robot are locked at zero and merged into
# torso_link, as in x2_lab where policies never command them. Joint order follows
# the URDF/MJCF (src/holosoma/holosoma/data/robots/x2, scripts/build_x2_assets.py)
# and x2_lab's X2_POLICY_JOINT_NAMES.
#
# Default pose and effort limits follow x2_lab, except the waist pitch/roll effort limit (see
# _X2_WAIST_MOTORS). Joint friction comes from x2_lab's system identification
# (x2_sysid_params.yaml, 2026-10-16); joint velocity limits from the official AgiBot X2 Ultra
# URDF v1.3.0 (nameplate "X2 Ultra", not "X2 Ultra -N").
#
# Armature is the joint-side value of the AgiBot motor sheet (2026-08-23: rotor inertia x gear
# ratio^2, as recorded in meetsitaram/GR00T-WholeBodyControl-X2
# gear_sonic/config/robot_plant/x2_ultra.yaml). The sysid above resolved one group only (hip yaw:
# 0.023-0.029, the sheet gives 0.0291); wrist pitch/roll are on neither source and keep an
# estimate. PD gains follow the rule of the G1 and K1 configs, kp = armature * w_n^2 and
# kd = 2 * zeta * armature * w_n (w_n = 2*pi*10 rad/s, zeta = 2), except the joints noted at the
# gains below.
#
# Until 2026-12-07 this config used x2_lab's AimDK gains (kp 40-200) and the sysid armature
# (0.026 / 0.003); runs and datasets made before then are not comparable with the current ones.
# ---------------------------------------------------------------------------
_X2_ARMATURE_PF90 = 6.06e-5 * 21.90582**2  # 0.029080: hips, knees, waist yaw
_X2_ARMATURE_PF70 = 2.21e-5 * 20.0**2  # 0.008840: ankle pitch, shoulder pitch / roll
_X2_ARMATURE_PF52 = 8.3e-6 * 19.42856**2  # 0.003133: ankle roll, shoulder yaw, elbow, wrist yaw, waist pitch / roll

_X2_NATURAL_FREQ = 10.0 * 2.0 * math.pi
_X2_DAMPING_RATIO = 2.0
_X2_STIFFNESS_PF90 = _X2_ARMATURE_PF90 * _X2_NATURAL_FREQ**2  # ~114.8
_X2_STIFFNESS_PF70 = _X2_ARMATURE_PF70 * _X2_NATURAL_FREQ**2  # ~34.9
_X2_STIFFNESS_PF52 = _X2_ARMATURE_PF52 * _X2_NATURAL_FREQ**2  # ~12.4
_X2_DAMPING_PF90 = 2.0 * _X2_DAMPING_RATIO * _X2_ARMATURE_PF90 * _X2_NATURAL_FREQ  # ~7.31
_X2_DAMPING_PF70 = 2.0 * _X2_DAMPING_RATIO * _X2_ARMATURE_PF70 * _X2_NATURAL_FREQ  # ~2.22
_X2_DAMPING_PF52 = 2.0 * _X2_DAMPING_RATIO * _X2_ARMATURE_PF52 * _X2_NATURAL_FREQ  # ~0.79

# Motor class: (effort [N m], velocity [rad/s], armature [kg m^2],
#               Coulomb friction [N m], viscous friction [N m s/rad])
_X2_MOTOR_PARAMS = {
    "m118": (118.0, 11.936, _X2_ARMATURE_PF90, 0.95, 0.35),  # hips, knees, waist yaw (friction measured)
    "m36": (36.0, 13.088, _X2_ARMATURE_PF70, 0.33, 0.12),  # ankle pitch, shoulder pitch/roll (friction measured)
    "m24": (24.0, 15.077, _X2_ARMATURE_PF52, 0.33, 0.12),  # ankle roll, shoulder yaw, elbow, wrist yaw (measured)
    "waist": (24.0, 13.088, _X2_ARMATURE_PF52, 0.33, 0.12),  # waist pitch/roll (friction not measured, see below)
    "m5": (2.2, 4.188, 0.001, 0.10, 0.02),  # wrist pitch/roll (estimated)
}

# Per-joint motor class in dof order.
_X2_LEG_MOTORS = ["m118"] * 4 + ["m36", "m24"]  # hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
# Waist pitch/roll friction was not identified; they use the 24 Nm motor (AgiBot datasheet) and
# take that group's measured friction. x2_lab and the official URDF v1.3.0 give 48 Nm for these
# two joints (x2_lab with armature 0.010); the velocity limit is the official one.
_X2_WAIST_MOTORS = ["m118", "waist", "waist"]  # yaw, pitch, roll
_X2_ARM_MOTORS = ["m36", "m36", "m24", "m24", "m24", "m5", "m5"]  # shoulder p/r/y, elbow, wrist y/p/r
_X2_MOTORS = _X2_LEG_MOTORS + _X2_LEG_MOTORS + _X2_WAIST_MOTORS + _X2_ARM_MOTORS + _X2_ARM_MOTORS


def _x2_per_motor(index: int):
    return [_X2_MOTOR_PARAMS[motor][index] for motor in _X2_MOTORS]


x2_ultra_29dof = RobotConfig(
    num_bodies=32,
    dof_obs_size=29,
    actions_dim=29,
    policy_obs_dim=-1,
    critic_obs_dim=-1,
    algo_obs_dim_dict={},
    key_bodies=["left_foot_contact_point", "right_foot_contact_point"],
    num_feet=2,
    foot_body_name="ankle_roll_link",
    foot_height_name="foot_contact_point",
    knee_name="knee_link",
    torso_name="torso_link",
    dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_pitch_joint",
        "waist_roll_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    upper_dof_names=[
        "waist_yaw_joint",
        "waist_pitch_joint",
        "waist_roll_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    upper_left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
    ],
    upper_right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    lower_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ],
    has_torso=True,
    has_upper_body_dof=True,
    left_ankle_dof_names=["left_ankle_pitch_joint", "left_ankle_roll_joint"],
    right_ankle_dof_names=["right_ankle_pitch_joint", "right_ankle_roll_joint"],
    knee_dof_names=["left_knee_joint", "right_knee_joint"],
    hips_dof_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
    ],
    # Joint limits from x2_lab's x2_ultra.xml.
    dof_pos_lower_limit_list=[
        -2.704,  # left_hip_pitch
        -0.235,  # left_hip_roll
        -1.684,  # left_hip_yaw
        0,  # left_knee
        -0.803,  # left_ankle_pitch
        -0.262,  # left_ankle_roll
        -2.704,  # right_hip_pitch
        -2.906,  # right_hip_roll
        -3.43,  # right_hip_yaw
        0,  # right_knee
        -0.803,  # right_ankle_pitch
        -0.2625,  # right_ankle_roll
        -3.43,  # waist_yaw
        -0.314,  # waist_pitch
        -0.488,  # waist_roll
        -3.08,  # left_shoulder_pitch
        -0.061,  # left_shoulder_roll
        -2.556,  # left_shoulder_yaw
        -2.3556,  # left_elbow
        -2.556,  # left_wrist_yaw
        -0.558,  # left_wrist_pitch
        -1.571,  # left_wrist_roll
        -3.08,  # right_shoulder_pitch
        -2.993,  # right_shoulder_roll
        -2.556,  # right_shoulder_yaw
        -2.3556,  # right_elbow
        -2.556,  # right_wrist_yaw
        -0.558,  # right_wrist_pitch
        -0.724,  # right_wrist_roll
    ],
    dof_pos_upper_limit_list=[
        2.556,  # left_hip_pitch
        2.906,  # left_hip_roll
        3.43,  # left_hip_yaw
        2.4073,  # left_knee
        0.453,  # left_ankle_pitch
        0.262,  # left_ankle_roll
        2.556,  # right_hip_pitch
        0.235,  # right_hip_roll
        1.684,  # right_hip_yaw
        2.4073,  # right_knee
        0.453,  # right_ankle_pitch
        0.2625,  # right_ankle_roll
        2.382,  # waist_yaw
        0.314,  # waist_pitch
        0.488,  # waist_roll
        2.04,  # left_shoulder_pitch
        2.993,  # left_shoulder_roll
        2.556,  # left_shoulder_yaw
        0,  # left_elbow
        2.556,  # left_wrist_yaw
        0.558,  # left_wrist_pitch
        0.724,  # left_wrist_roll
        2.04,  # right_shoulder_pitch
        0.061,  # right_shoulder_roll
        2.556,  # right_shoulder_yaw
        0,  # right_elbow
        2.556,  # right_wrist_yaw
        0.558,  # right_wrist_pitch
        1.571,  # right_wrist_roll
    ],
    dof_vel_limit_list=_x2_per_motor(1),
    dof_effort_limit_list=_x2_per_motor(0),
    dof_armature_list=_x2_per_motor(2),
    # IsaacSim's joint friction model: static = dynamic = identified Coulomb friction,
    # plus the identified viscous term. MuJoCo reads the same values from the MJCF.
    dof_joint_friction_list=_x2_per_motor(3),
    dof_joint_dynamic_friction_list=_x2_per_motor(3),
    dof_joint_viscous_friction_list=_x2_per_motor(4),
    # Depth-first order of the URDF tree; the foot contact points are kept via
    # dont_collapse="true".
    body_names=[
        "pelvis",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "left_foot_contact_point",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
        "right_foot_contact_point",
        "waist_yaw_link",
        "waist_pitch_link",
        "torso_link",
        "left_shoulder_pitch_link",
        "left_shoulder_roll_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "left_wrist_pitch_link",
        "left_wrist_roll_link",
        "right_shoulder_pitch_link",
        "right_shoulder_roll_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
        "right_wrist_pitch_link",
        "right_wrist_roll_link",
    ],
    terminate_after_contacts_on=["pelvis", "torso", "shoulder", "hip"],
    penalize_contacts_on=["pelvis", "torso", "shoulder", "hip"],
    init_state=RobotInitState(
        pos=[0.0, 0.0, 0.66],  # x,y,z [m]
        rot=[0.0, 0.0, 0.0, 1.0],  # x,y,z,w [quat]
        lin_vel=[0.0, 0.0, 0.0],  # x,y,z [m/s]
        ang_vel=[0.0, 0.0, 0.0],  # x,y,z [rad/s]
        # Same standing pose as x2_lab's X2_DEFAULT_JOINT_POS.
        default_joint_angles={
            "left_hip_pitch_joint": -0.312,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.669,
            "left_ankle_pitch_joint": -0.363,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.312,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.669,
            "right_ankle_pitch_joint": -0.363,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "waist_roll_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": -0.3,
            "left_wrist_yaw_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_roll_joint": 0.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": -0.3,
            "right_wrist_yaw_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
        },
    ),
    randomize_link_body_names=[
        "pelvis",
        "torso_link",
        "left_hip_pitch_link",
        "left_hip_roll_link",
        "left_hip_yaw_link",
        "left_knee_link",
        "right_hip_pitch_link",
        "right_hip_roll_link",
        "right_hip_yaw_link",
        "right_knee_link",
    ],
    waist_dof_names=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    waist_yaw_dof_name="waist_yaw_joint",
    waist_roll_dof_name="waist_roll_joint",
    waist_pitch_dof_name="waist_pitch_joint",
    arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    left_arm_dof_names=[
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
    ],
    right_arm_dof_names=[
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
    ],
    symmetry_joint_names={
        "left_hip_pitch_joint": "right_hip_pitch_joint",
        "left_hip_roll_joint": "right_hip_roll_joint",
        "left_hip_yaw_joint": "right_hip_yaw_joint",
        "left_knee_joint": "right_knee_joint",
        "left_ankle_pitch_joint": "right_ankle_pitch_joint",
        "left_ankle_roll_joint": "right_ankle_roll_joint",
        "right_hip_pitch_joint": "left_hip_pitch_joint",
        "right_hip_roll_joint": "left_hip_roll_joint",
        "right_hip_yaw_joint": "left_hip_yaw_joint",
        "right_knee_joint": "left_knee_joint",
        "right_ankle_pitch_joint": "left_ankle_pitch_joint",
        "right_ankle_roll_joint": "left_ankle_roll_joint",
        "waist_yaw_joint": "waist_yaw_joint",
        "waist_pitch_joint": "waist_pitch_joint",
        "waist_roll_joint": "waist_roll_joint",
        "left_shoulder_pitch_joint": "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint": "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint": "right_shoulder_yaw_joint",
        "left_elbow_joint": "right_elbow_joint",
        "left_wrist_yaw_joint": "right_wrist_yaw_joint",
        "left_wrist_pitch_joint": "right_wrist_pitch_joint",
        "left_wrist_roll_joint": "right_wrist_roll_joint",
        "right_shoulder_pitch_joint": "left_shoulder_pitch_joint",
        "right_shoulder_roll_joint": "left_shoulder_roll_joint",
        "right_shoulder_yaw_joint": "left_shoulder_yaw_joint",
        "right_elbow_joint": "left_elbow_joint",
        "right_wrist_yaw_joint": "left_wrist_yaw_joint",
        "right_wrist_pitch_joint": "left_wrist_pitch_joint",
        "right_wrist_roll_joint": "left_wrist_roll_joint",
    },
    flip_sign_joint_names=[
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_ankle_roll_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_wrist_yaw_joint",
        "left_wrist_roll_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_wrist_yaw_joint",
        "right_wrist_roll_joint",
    ],
    apply_dof_armature_in_isaacgym=True,
    contact_pairs_multiplier=16,
    control=RobotControlConfig(
        control_type="P",
        # Keys are matched as substrings of the dof name (without "_joint"). Gains follow the
        # armature rule (see the X2 header above) except three groups, which take the gains of the
        # vendor motion controller (STAND_DEFAULT, as recorded in the same GR00T-WholeBodyControl-X2
        # repository's gear_sonic_deploy/configs/real_deploy_tuning/expressive.yaml):
        # - Waist pitch / roll, kp 40 / kd 5. The rule assumes the joint moves about its armature;
        #   here it carries the upper body (about 1.3 / 1.8 kg m^2, 430 / 580 times the armature)
        #   and the rule's 12.4 / 0.79 leaves a damping ratio of about 0.1 on that load.
        # - Ankle roll, kp 30 / kd 2. FastSAC keeps the PD target inside the joint range, so the
        #   joint can ask at most kp * range: 3.2 Nm with the rule's 12.4 over +-0.262 rad, 7.9 Nm
        #   with 30 (the G1 config reaches 7.5 Nm the same way). Waist pitch has the same bound:
        #   12.6 Nm at kp 40 over +-0.314 rad, against a 24 Nm motor.
        # Wrist pitch / roll are on no motor sheet and keep x2_lab's gains.
        stiffness={
            "hip_pitch": _X2_STIFFNESS_PF90,
            "hip_roll": _X2_STIFFNESS_PF90,
            "hip_yaw": _X2_STIFFNESS_PF90,
            "knee": _X2_STIFFNESS_PF90,
            "ankle_pitch": _X2_STIFFNESS_PF70,
            "ankle_roll": 30.0,
            "waist_yaw": _X2_STIFFNESS_PF90,
            "waist_pitch": 40.0,
            "waist_roll": 40.0,
            "shoulder_pitch": _X2_STIFFNESS_PF70,
            "shoulder_roll": _X2_STIFFNESS_PF70,
            "shoulder_yaw": _X2_STIFFNESS_PF52,
            "elbow": _X2_STIFFNESS_PF52,
            "wrist_yaw": _X2_STIFFNESS_PF52,
            "wrist_pitch": 20.0,
            "wrist_roll": 20.0,
        },
        damping={
            "hip_pitch": _X2_DAMPING_PF90,
            "hip_roll": _X2_DAMPING_PF90,
            "hip_yaw": _X2_DAMPING_PF90,
            "knee": _X2_DAMPING_PF90,
            "ankle_pitch": _X2_DAMPING_PF70,
            "ankle_roll": 2.0,
            "waist_yaw": _X2_DAMPING_PF90,
            "waist_pitch": 5.0,
            "waist_roll": 5.0,
            "shoulder_pitch": _X2_DAMPING_PF70,
            "shoulder_roll": _X2_DAMPING_PF70,
            "shoulder_yaw": _X2_DAMPING_PF52,
            "elbow": _X2_DAMPING_PF52,
            "wrist_yaw": _X2_DAMPING_PF52,
            "wrist_pitch": 2.0,
            "wrist_roll": 2.0,
        },
        # Per-joint scale = 0.25 * effort_limit / kp, the formula of x2_lab's
        # X2_TRACKING_ACTION_SCALE. Only the PPO presets use it; with these gains the scales are
        # not x2_lab's, so PPO policies do not transfer to the x2_lab contract unchanged. The WBT
        # FastSAC and offline presets override it to 1.0, the loco FastSAC preset to a uniform 0.25.
        action_scale=0.25,
        action_scales_by_effort_limit_over_p_gain=True,
        action_clip_value=100.0,
        clip_actions=True,
        clip_torques=True,
    ),
    asset=RobotAssetConfig(
        asset_root="@holosoma/data/robots",
        collapse_fixed_joints=True,
        replace_cylinder_with_capsule=True,
        flip_visual_attachments=False,
        armature=0.001,
        thickness=0.01,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        angular_damping=0.0,
        linear_damping=0.0,
        urdf_file="x2/x2_ultra_29dof.urdf",
        usd_file=None,
        xml_file="x2/x2_ultra_29dof.xml",
        robot_type="x2_ultra_29dof",
        enable_self_collisions=True,
        default_dof_drive_mode=3,
        fix_base_link=False,
    ),
    bridge=RobotBridgeConfig(
        # No holosoma bridge/SDK adapter exists for X2 yet; sim2sim and real-robot
        # deployment go through x2_deploy (AimDK ROS 2).
        sdk_type="x2",
        motor_type="serial",
    ),
    knee_joint_min_threshold=0.2,
)

DEFAULTS = {
    "g1_29dof": g1_29dof,
    "t1_29dof_waist_wrist": t1_29dof_waist_wrist,
    "g1_29dof_w_object": g1_29dof_w_object,
    "k1_23dof": k1_23dof,
    "x2_ultra_29dof": x2_ultra_29dof,
}
