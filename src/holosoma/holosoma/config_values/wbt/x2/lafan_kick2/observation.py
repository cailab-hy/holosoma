"""Observation configuration isolated for the lafan-kick2 task."""

from copy import deepcopy

from holosoma.config_values.wbt.x2.observation import x2_ultra_29dof_wbt_observation

x2_ultra_29dof_wbt_lafan_kick2_observation = deepcopy(x2_ultra_29dof_wbt_observation)


__all__ = ["x2_ultra_29dof_wbt_lafan_kick2_observation"]
