"""Default action manager configurations."""

from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos
from holosoma.config_values.loco.t1.action import t1_29dof_joint_pos
from holosoma.config_values.loco.k1.action import k1_23dof_joint_pos
from holosoma.config_values.loco.x2.action import x2_ultra_29dof_joint_pos

none = None

DEFAULTS = {
    "none": none,
    "t1_29dof_joint_pos": t1_29dof_joint_pos,
    "g1_29dof_joint_pos": g1_29dof_joint_pos,
    "k1_23dof_joint_pos": k1_23dof_joint_pos,
    "x2_ultra_29dof_joint_pos": x2_ultra_29dof_joint_pos,
}
