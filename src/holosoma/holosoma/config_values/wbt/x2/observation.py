"""Whole-body tracking observation presets for the AgiBot X2 Ultra (29-DoF) robot.

The WBT observation terms are robot-agnostic (dof/body dimensions are resolved from the
robot config at runtime), so X2 Ultra reuses the G1 layout.
"""

from copy import deepcopy

from holosoma.config_values.wbt.g1.observation import g1_29dof_wbt_observation

x2_ultra_29dof_wbt_observation = deepcopy(g1_29dof_wbt_observation)

__all__ = ["x2_ultra_29dof_wbt_observation"]
