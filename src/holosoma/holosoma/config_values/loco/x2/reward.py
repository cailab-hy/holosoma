"""Locomotion reward presets for the AgiBot X2 Ultra (29-DoF) robot.

Port of the G1 PPO reward (``loco/g1/reward.py: g1_29dof_loco``) with the same terms and weights.
``x2_ultra_29dof_loco_fast_sac`` ports the G1 FastSAC reward (alive weight 10) and adds two
foot-impact penalties (see the comment above it).
Robot-specific checks (MuJoCo FK on data/robots/x2/x2_ultra_29dof.xml at the default pose):

* Feet: ``feet_phase`` reads the height of ``left/right_foot_contact_point`` (73.2 mm below the
  ankle-roll frame, 0.3 mm above the floor at the default pose; G1: 1.7 mm below), so the stance
  target 0 carries over. ``penalty_feet_ori`` / ``penalty_close_feet_xy`` use the
  ``ankle_roll_link`` bodies, whose frames are as flat as the G1 ones at the default pose (feet_ori
  term 0.006 on both robots).
* ``swing_height`` stays 0.09 m: the X2 leg (thigh + shank 0.610 m) is 7% shorter than the G1 leg
  (0.657 m), and the shorter T1 keeps 0.09 as well.
* ``close_feet_threshold`` stays 0.15 m: the X2 default stance is 0.274 m wide (G1 0.237 m).
* ``pose_weights`` follow the X2 dof order (legs as G1; then waist yaw, pitch, roll; arms with
  wrist yaw, pitch, roll). The leg weights are per joint and identical in both orders; waist and
  arm joints all take 50 as on the G1, so the vector equals the G1 one.
* The G1 loco reward has no base-height term, so none is added here. For reference, the X2 pelvis
  stands 0.641 m above the floor at the default pose (G1 0.757 m).
"""

from dataclasses import replace

from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg

# fmt: off
_X2_POSE_WEIGHTS = [
    # left leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    0.01, 1.0, 5.0, 0.01, 5.0, 5.0,
    # right leg
    0.01, 1.0, 5.0, 0.01, 5.0, 5.0,
    # waist: yaw, pitch, roll
    50.0, 50.0, 50.0,
    # left arm: shoulder pitch, roll, yaw, elbow, wrist yaw, pitch, roll
    50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0,
    # right arm
    50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0,
]
# fmt: on
assert len(_X2_POSE_WEIGHTS) == 29

x2_ultra_29dof_loco = RewardManagerCfg(
    only_positive_rewards=False,
    terms={
        "tracking_lin_vel": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:tracking_lin_vel",
            weight=2.0,
            params={"tracking_sigma": 0.25},
        ),
        "tracking_ang_vel": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:tracking_ang_vel",
            weight=1.5,
            params={"tracking_sigma": 0.25},
        ),
        "penalty_ang_vel_xy": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_ang_vel_xy",
            weight=-1.0,
            params={},
            tags=["penalty_curriculum"],
        ),
        "penalty_orientation": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_orientation",
            weight=-10.0,
            params={},
            tags=["penalty_curriculum"],
        ),
        "penalty_action_rate": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_action_rate",
            weight=-2.0,
            params={},
            tags=["penalty_curriculum"],
        ),
        "feet_phase": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:feet_phase",
            weight=5.0,
            params={"swing_height": 0.09, "tracking_sigma": 0.008},
        ),
        "pose": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:pose",
            weight=-0.5,
            params={"pose_weights": list(_X2_POSE_WEIGHTS)},
            tags=["penalty_curriculum"],
        ),
        "penalty_close_feet_xy": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_close_feet_xy",
            weight=-10.0,
            params={"close_feet_threshold": 0.15},
            tags=["penalty_curriculum"],
        ),
        "penalty_feet_ori": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_feet_ori",
            weight=-5.0,
            params={},
            tags=["penalty_curriculum"],
        ),
        "alive": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:alive",
            weight=1.0,
            params={},
        ),
    },
)

# X2 body weight for the contact-force threshold: nominal mass 41.97 kg (sum of the URDF link masses);
# with the startup mass randomization the per-env mass is 40.9-47.2 kg.
_X2_NOMINAL_WEIGHT_N = 41.97 * 9.81

# FastSAC preset: port of the G1 FastSAC reward (``g1_29dof_loco_fast_sac``: the PPO terms with alive
# weight 10 instead of 1) plus two foot-impact penalties. The PPO port lands each foot flat at about
# 0.85-0.9 m/s (validation/results/x2_loco/foot_impact/README.md): the G1 reward has no impact term
# and the feet_phase reference is still 5-6 cm high at the measured touchdown, so dropping the foot
# pays. MuJoCo Playground's G1 joystick reward keeps a contact-force cost for this reason.
#   penalty_feet_landing_vel: downward sole speed over 0.2 m/s inside 5 cm of the ground, squared
#     (about 0.5 (m/s)^2 per touchdown at the PPO behaviour, so about -2.4 per touchdown before dt).
#   penalty_feet_contact_force: per-foot force over 1.5 x nominal body weight (618 N), capped at
#     1500 N. Needs contact_sensor_history_length = 4 (set in the experiment) to see every physics
#     step; the threshold is for the 200 Hz simulation.
x2_ultra_29dof_loco_fast_sac = RewardManagerCfg(
    only_positive_rewards=x2_ultra_29dof_loco.only_positive_rewards,
    terms={
        **{
            name: (replace(term, weight=10.0) if name == "alive" else term)
            for name, term in x2_ultra_29dof_loco.terms.items()
        },
        "penalty_feet_landing_vel": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_feet_landing_vel",
            weight=-5.0,
            params={"band_height": 0.05, "vel_deadzone": 0.2},
            tags=["penalty_curriculum"],
        ),
        "penalty_feet_contact_force": RewardTermCfg(
            func="holosoma.managers.reward.terms.locomotion:penalty_feet_contact_force",
            weight=-0.005,
            params={"force_threshold": round(1.5 * _X2_NOMINAL_WEIGHT_N, 1), "max_excess": 1500.0},
            tags=["penalty_curriculum"],
        ),
    },
)

__all__ = ["x2_ultra_29dof_loco", "x2_ultra_29dof_loco_fast_sac"]
