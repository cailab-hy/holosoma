"""Locomotion curriculum presets for the AgiBot X2 Ultra (29-DoF) robot.

Same penalty curricula as the G1 presets (``loco/g1/curriculum.py``: ``g1_29dof_curriculum`` for
PPO, ``g1_29dof_curriculum_fast_sac`` for FastSAC).
The thresholds are episode lengths in steps and do not depend on the robot.
"""

from holosoma.config_types.curriculum import CurriculumManagerCfg, CurriculumTermCfg

x2_ultra_29dof_curriculum = CurriculumManagerCfg(
    params={
        "num_compute_average_epl": 1000,
    },
    setup_terms={
        "average_episode_tracker": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
            params={},
        ),
        "penalty_curriculum": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:PenaltyCurriculum",
            params={
                "enabled": True,
                "tag": "penalty_curriculum",
                "initial_scale": 0.1,
                "min_scale": 0.0,
                "max_scale": 1.0,
                "level_down_threshold": 150.0,
                "level_up_threshold": 750.0,
                "degree": 0.00025,
            },
        ),
    },
    reset_terms={},
    step_terms={},
)

# FastSAC: same as the G1 FastSAC preset (``g1_29dof_curriculum_fast_sac``): penalties start at half
# scale, never go below it, and ramp faster.
x2_ultra_29dof_curriculum_fast_sac = CurriculumManagerCfg(
    params={
        "num_compute_average_epl": 1000,
    },
    setup_terms={
        "average_episode_tracker": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
            params={},
        ),
        "penalty_curriculum": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:PenaltyCurriculum",
            params={
                "enabled": True,
                "tag": "penalty_curriculum",
                "initial_scale": 0.5,
                "min_scale": 0.5,
                "max_scale": 1.0,
                "level_down_threshold": 150.0,
                "level_up_threshold": 750.0,
                "degree": 0.001,
            },
        ),
    },
    reset_terms={},
    step_terms={},
)

__all__ = ["x2_ultra_29dof_curriculum", "x2_ultra_29dof_curriculum_fast_sac"]
