"""Termination configuration isolated for the lafan-dance1 task."""

from copy import deepcopy

from holosoma.config_values.wbt.x2.termination import x2_ultra_29dof_wbt_termination

x2_ultra_29dof_wbt_lafan_dance1_termination = deepcopy(x2_ultra_29dof_wbt_termination)


__all__ = ["x2_ultra_29dof_wbt_lafan_dance1_termination"]
