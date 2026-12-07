"""X2 Ultra lafan-dance1 FastSAC teacher on the soft-gain robot variant.

The existing ``x2_ultra_29dof_wbt_lafan_dance1_fast_sac`` preset with one thing changed: the robot is
``x2_ultra_29dof_soft_gains`` (motor sheet armature, BeyondMimic-style PD gains; see
``holosoma.config_values.wbt.x2.soft_gains``). Reward, observation, termination, command, curriculum,
randomization and the algorithm settings are the existing preset's. Action delay randomization stays
off as there, so a difference between the two teachers comes from the armature and the gains.

The preset writes its transitions to its own file; the dataset of the existing preset is not touched.
"""

from dataclasses import replace

from holosoma.config_values.wbt.x2.lafan_dance1.experiment import x2_ultra_29dof_wbt_lafan_dance1_fast_sac
from holosoma.config_values.wbt.x2.soft_gains import x2_ultra_29dof_soft_gains

_BASE = x2_ultra_29dof_wbt_lafan_dance1_fast_sac

_FAST_SAC_SOFT_GAINS_DATASET = "offline_data/x2_ultra_29dof_wbt_lafan_dance1_fastsac_soft_gains_dataset.h5"


def _robot_unit_action_scale():
    # The same overrides the existing FastSAC preset applies to the base robot: self collisions on, the
    # spawn height, and one action unit = 1 rad. Exported policies need action_scale 1.0 in the deploy
    # contract.
    return replace(
        x2_ultra_29dof_soft_gains,
        asset=replace(x2_ultra_29dof_soft_gains.asset, enable_self_collisions=_BASE.robot.asset.enable_self_collisions),
        init_state=replace(x2_ultra_29dof_soft_gains.init_state, pos=list(_BASE.robot.init_state.pos)),
        control=replace(
            x2_ultra_29dof_soft_gains.control,
            action_scale=_BASE.robot.control.action_scale,
            action_scales_by_effort_limit_over_p_gain=_BASE.robot.control.action_scales_by_effort_limit_over_p_gain,
        ),
    )


x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains = replace(
    _BASE,
    training=replace(_BASE.training, name="x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains_manager"),
    algo=replace(
        _BASE.algo,
        config=replace(_BASE.algo.config, offline_dataset_path=_FAST_SAC_SOFT_GAINS_DATASET),
    ),
    robot=_robot_unit_action_scale(),
)

__all__ = ["x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains"]
