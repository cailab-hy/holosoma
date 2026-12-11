"""Armature and PD gains of the X2 Ultra robot config (motor sheet armature, BeyondMimic-style gains)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from holosoma.config_values import experiment, robot

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO_ROOT / "src/holosoma/holosoma/data/robots"
RETARGETING_DIR = REPO_ROOT / "src/holosoma_retargeting/holosoma_retargeting/models/x2"

X2 = robot.x2_ultra_29dof

W_N = 2.0 * math.pi * 10.0
PF90, PF70, PF52 = 6.06e-5 * 21.90582**2, 2.21e-5 * 20.0**2, 8.3e-6 * 19.42856**2


def _rule(armature: float) -> tuple[float, float, float]:
    return armature, armature * W_N**2, 4.0 * armature * W_N


# gain-table key -> (armature, kp, kd)
EXPECTED = {
    **dict.fromkeys(("hip_pitch", "hip_roll", "hip_yaw", "knee", "waist_yaw"), _rule(PF90)),
    **dict.fromkeys(("ankle_pitch", "shoulder_pitch", "shoulder_roll"), _rule(PF70)),
    **dict.fromkeys(("shoulder_yaw", "elbow", "wrist_yaw"), _rule(PF52)),
    "ankle_roll": (PF52, 30.0, 2.0),
    "waist_pitch": (PF52, 40.0, 5.0),
    "waist_roll": (PF52, 40.0, 5.0),
    "wrist_pitch": (0.001, 20.0, 2.0),
    "wrist_roll": (0.001, 20.0, 2.0),
}

UNIT_ACTION_SCALE_PRESETS = [
    f"x2_ultra_29dof_wbt{motion}_fast_sac{suffix}"
    for motion in ("", "_lafan_kick2", "_lafan_dance1")
    for suffix in ("", "_episode_data")
]


def _key(dof_name: str) -> str:
    keys = [key for key in EXPECTED if key in dof_name]
    assert len(keys) == 1, (dof_name, keys)
    return keys[0]


def test_armature_and_gains_per_joint():
    assert set(X2.control.stiffness) == set(EXPECTED) == set(X2.control.damping)
    for index, name in enumerate(X2.dof_names):
        armature, kp, kd = EXPECTED[_key(name)]
        assert X2.dof_armature_list[index] == pytest.approx(armature, rel=1e-12), name
        assert X2.control.stiffness[_key(name)] == pytest.approx(kp, rel=1e-12), name
        assert X2.control.damping[_key(name)] == pytest.approx(kd, rel=1e-12), name


@pytest.mark.parametrize(
    "path",
    [ROBOT_DIR / X2.asset.xml_file, RETARGETING_DIR / "x2_29dof.xml", RETARGETING_DIR / "x2_29dof_w_largebox.xml"],
    ids=lambda p: p.name,
)
def test_mjcf_armature_matches_the_config(path):
    found = dict(re.findall(r'<joint name="([^"]+)"[^>]*?\barmature="([^"]+)"', path.read_text()))
    for name, value in zip(X2.dof_names, X2.dof_armature_list):
        assert float(found[name]) == pytest.approx(value, rel=1e-5), name


def test_no_second_mjcf_or_robot_variant():
    assert sorted(p.name for p in (ROBOT_DIR / "x2").glob("*.xml")) == ["x2_ultra_29dof.xml"]
    assert not [name for name in experiment.DEFAULTS if "soft_gains" in name]


@pytest.mark.parametrize("name", UNIT_ACTION_SCALE_PRESETS)
def test_fast_sac_presets_use_the_robot_gains_with_unit_action_scale(name):
    preset_robot = experiment.DEFAULTS[name].robot
    assert preset_robot.dof_armature_list == X2.dof_armature_list
    assert preset_robot.control.stiffness == X2.control.stiffness
    assert preset_robot.control.damping == X2.control.damping
    assert preset_robot.asset.xml_file == X2.asset.xml_file
    assert preset_robot.control.action_scale == 1.0
    assert preset_robot.control.action_scales_by_effort_limit_over_p_gain is False
