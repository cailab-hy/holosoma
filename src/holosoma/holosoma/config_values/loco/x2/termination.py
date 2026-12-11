"""Locomotion termination presets for the AgiBot X2 Ultra (29-DoF) robot.

Same terms as ``loco/g1/termination.py``. The contact bodies come from
``robot.x2_ultra_29dof.terminate_after_contacts_on`` (substrings "pelvis", "torso", "shoulder",
"hip"): pelvis, torso_link, the six hip links and the six shoulder links. Unlike the G1 (which has
no "torso" entry and self-collisions off), the X2 runs with self-collisions on, so an arm hitting
the torso or a hip link also ends the episode. At the default pose the closest such pair is a
forearm 107 mm from its hip-roll link (MuJoCo, x2_ultra_29dof.xml); pelvis / hip-roll links are
7 mm apart there and cannot touch within the joint limits (see data/robots/x2/README.md).
"""

from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg

x2_ultra_29dof_termination = TerminationManagerCfg(
    terms={
        "contact": TerminationTermCfg(
            func="holosoma.managers.termination.terms.locomotion:contact_forces_exceeded",
            params={
                "force_threshold": 1.0,
                "contact_indices_attr": "termination_contact_indices",
            },
        ),
        "timeout": TerminationTermCfg(
            func="holosoma.managers.termination.terms.common:timeout_exceeded",
            is_timeout=True,
        ),
    }
)

__all__ = ["x2_ultra_29dof_termination"]
