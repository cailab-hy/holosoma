"""Reward configurations isolated for the lafan-dance1 task."""

from copy import deepcopy

from holosoma.config_values.wbt.x2.reward import (
    x2_ultra_29dof_wbt_fast_sac_reward_base,
    x2_ultra_29dof_wbt_reward,
)

x2_ultra_29dof_wbt_lafan_dance1_reward = deepcopy(x2_ultra_29dof_wbt_reward)
x2_ultra_29dof_wbt_lafan_dance1_fast_sac_reward = deepcopy(x2_ultra_29dof_wbt_fast_sac_reward_base)


__all__ = [
    "x2_ultra_29dof_wbt_lafan_dance1_fast_sac_reward",
    "x2_ultra_29dof_wbt_lafan_dance1_reward",
]
