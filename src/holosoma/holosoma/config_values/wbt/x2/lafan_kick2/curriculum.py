"""Curriculum configuration isolated for the lafan-kick2 task."""

from copy import deepcopy

from holosoma.config_values.wbt.x2.curriculum import x2_ultra_29dof_wbt_curriculum

x2_ultra_29dof_wbt_lafan_kick2_curriculum = deepcopy(x2_ultra_29dof_wbt_curriculum)


__all__ = ["x2_ultra_29dof_wbt_lafan_kick2_curriculum"]
