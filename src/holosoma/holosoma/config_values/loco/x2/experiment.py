"""Locomotion (velocity-command walking) experiment presets for the AgiBot X2 Ultra (29-DoF) robot.

Ports of the G1 PPO preset (``loco/g1/experiment.py: g1_29dof``) and of the G1 FastSAC preset
(``g1_29dof_fast_sac``, as ``x2_ultra_29dof_fast_sac`` with foot-impact penalties added). The robot is
``robot.x2_ultra_29dof`` with its current gains (the armature-rule "soft" gains of 2026-12-07); the
PD gains are not overridden here.
"""

from dataclasses import replace

from holosoma.config_types.experiment import ExperimentConfig, TrainingConfig
from holosoma.config_values import (
    action,
    algo,
    command,
    curriculum,
    observation,
    randomization,
    reward,
    robot,
    simulator,
    termination,
    terrain,
)

# Spawn height of the pelvis above the terrain origin. The G1 preset spawns at 0.80 m: its pelvis
# stands at 0.757 m at the default pose and reaches 0.800 m with the straightest legs the reset
# randomization (joint_pos_scale_range [0.5, 1.5]) can produce, so no reset pose starts with the
# feet in the floor. The same two numbers for the X2 (MuJoCo FK, x2_ultra_29dof.xml) are 0.641 m and
# 0.685 m. The robot default (0.66 m, also used by the WBT presets, which reset to the reference
# motion instead) would start the straightest reset poses up to 25 mm inside the floor.
_X2_LOCO_SPAWN_HEIGHT = 0.685


def _x2_loco_robot():
    # Self-collisions on, as in the X2 WBT presets (the X2 colliders are built for it, see
    # data/robots/x2/README.md). The PPO preset keeps the robot's per-joint action scale
    # 0.25 * effort_limit / kp (action_scales_by_effort_limit_over_p_gain=True); the FastSAC preset
    # replaces it, see _x2_loco_fast_sac_robot.
    return replace(
        robot.x2_ultra_29dof,
        asset=replace(robot.x2_ultra_29dof.asset, enable_self_collisions=True),
        init_state=replace(robot.x2_ultra_29dof.init_state, pos=[0.0, 0.0, _X2_LOCO_SPAWN_HEIGHT]),
    )


def _x2_loco_fast_sac_robot():
    # FastSAC: uniform action_scale 0.25 as in the G1 FastSAC loco preset (robot.g1_29dof), instead of
    # the PPO per-joint 0.25 * effort_limit / kp. FastSAC bounds each action by max_range / action_scale
    # and penalty_action_rate works in action units, so the per-joint scale (wrist pitch/roll 0.0275)
    # would make the wrist bounds 20-57 units and the initial action-rate penalty about 4x the G1 one,
    # pushing early returns far below the critic support (v_min -20). The PD-target range in radians
    # is the same; kp, kd and effort limits are unchanged. Policies exported from this preset need
    # action_scale 0.25 (uniform) in the deploy contract.
    base = _x2_loco_robot()
    return replace(
        base,
        control=replace(base.control, action_scale=0.25, action_scales_by_effort_limit_over_p_gain=False),
    )


x2_ultra_29dof = ExperimentConfig(
    env_class="holosoma.envs.locomotion.locomotion_manager.LeggedRobotLocomotionManager",
    training=TrainingConfig(project="hv-x2-manager", name="x2_ultra_29dof_manager"),
    algo=replace(algo.ppo, config=replace(algo.ppo.config, num_learning_iterations=25000, use_symmetry=True)),
    # The X2 presets run on IsaacSim (the G1 loco presets default to IsaacGym).
    simulator=simulator.isaacsim,
    robot=_x2_loco_robot(),
    terrain=terrain.terrain_locomotion_mix,
    observation=observation.x2_ultra_29dof_loco_single_wolinvel,
    action=action.x2_ultra_29dof_joint_pos,
    termination=termination.x2_ultra_29dof_termination,
    randomization=randomization.x2_ultra_29dof_randomization,
    command=command.x2_ultra_29dof_command,
    curriculum=curriculum.x2_ultra_29dof_curriculum,
    reward=reward.x2_ultra_29dof_loco,
    # No nightly thresholds: the G1 ones are not validated for the X2.
)

# FastSAC: port of the G1 FastSAC preset (``g1_29dof_fast_sac``: 50000 iterations, symmetry, FastSAC
# curriculum and reward) with the X2 foot-impact penalties of ``x2_ultra_29dof_loco_fast_sac``. The
# contact sensor keeps all 4 physics steps of a control step (decimation 4; the default history is
# 3), so penalty_feet_contact_force sees every touchdown spike. Termination reads
# simulator.contact_forces, not the history, so it is unaffected.
x2_ultra_29dof_fast_sac = ExperimentConfig(
    env_class="holosoma.envs.locomotion.locomotion_manager.LeggedRobotLocomotionManager",
    training=TrainingConfig(project="hv-x2-manager", name="x2_ultra_29dof_fast_sac_manager"),
    algo=replace(
        algo.fast_sac,
        config=replace(
            algo.fast_sac.config,
            num_learning_iterations=50000,
            use_symmetry=True,
            # FastSAC writes its training transitions to this file ("w" mode); a dedicated path keeps
            # it from clashing with other FastSAC runs that use the generic default.
            offline_dataset_path="offline_data/x2_ultra_29dof_loco_fastsac_dataset.h5",
        ),
    ),
    simulator=replace(
        simulator.isaacsim,
        config=replace(
            simulator.isaacsim.config,
            contact_sensor_history_length=simulator.isaacsim.config.sim.control_decimation,
        ),
    ),
    robot=_x2_loco_fast_sac_robot(),
    terrain=terrain.terrain_locomotion_mix,
    observation=observation.x2_ultra_29dof_loco_single_wolinvel,
    action=action.x2_ultra_29dof_joint_pos,
    termination=termination.x2_ultra_29dof_termination,
    randomization=randomization.x2_ultra_29dof_randomization,
    command=command.x2_ultra_29dof_command,
    curriculum=curriculum.x2_ultra_29dof_curriculum_fast_sac,
    reward=reward.x2_ultra_29dof_loco_fast_sac,
)

__all__ = ["x2_ultra_29dof", "x2_ultra_29dof_fast_sac"]
