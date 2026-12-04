"""Termination configuration isolated for the lafan-kick2 task."""

from copy import deepcopy

from holosoma.config_values.wbt.x2.termination import x2_ultra_29dof_wbt_termination

x2_ultra_29dof_wbt_lafan_kick2_termination = deepcopy(x2_ultra_29dof_wbt_termination)


__all__ = ["x2_ultra_29dof_wbt_lafan_kick2_termination"]
