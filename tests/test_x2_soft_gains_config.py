"""Consistency checks for the X2 Ultra soft-gain robot variant and its FastSAC teacher preset."""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import pytest

from holosoma.config_values import experiment, robot
from holosoma.config_values.wbt.x2.lafan_dance1.experiment import x2_ultra_29dof_wbt_lafan_dance1_fast_sac
from holosoma.config_values.wbt.x2.lafan_dance1.experiment_soft_gains import (
    x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains,
)
from holosoma.config_values.wbt.x2.soft_gains import x2_ultra_29dof_soft_gains

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO_ROOT / "src/holosoma/holosoma/data/robots"

BASE = robot.x2_ultra_29dof
SOFT = x2_ultra_29dof_soft_gains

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


def _key(dof_name: str) -> str:
    keys = [key for key in EXPECTED if key in dof_name]
    assert len(keys) == 1, (dof_name, keys)
    return keys[0]


def _differing_fields(a, b) -> set[str]:
    return {f.name for f in dataclasses.fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def test_armature_and_gains_per_joint():
    assert set(SOFT.control.stiffness) == set(EXPECTED) == set(SOFT.control.damping)
    for index, name in enumerate(SOFT.dof_names):
        armature, kp, kd = EXPECTED[_key(name)]
        assert SOFT.dof_armature_list[index] == pytest.approx(armature, rel=1e-12), name
        assert SOFT.control.stiffness[_key(name)] == pytest.approx(kp, rel=1e-12), name
        assert SOFT.control.damping[_key(name)] == pytest.approx(kd, rel=1e-12), name


def test_only_armature_gains_and_mjcf_differ_from_the_base_robot():
    assert _differing_fields(BASE, SOFT) == {"dof_armature_list", "control", "asset"}
    assert _differing_fields(BASE.control, SOFT.control) == {"stiffness", "damping"}
    assert _differing_fields(BASE.asset, SOFT.asset) == {"xml_file"}


def test_base_robot_keeps_its_values():
    assert BASE.control.stiffness["waist_pitch"] == 200.0
    assert BASE.control.damping["waist_pitch"] == 5.0
    assert BASE.dof_armature_list[:6] == [0.026] * 4 + [0.003, 0.003]
    assert BASE.asset.xml_file == "x2/x2_ultra_29dof.xml"
    assert robot.DEFAULTS["x2_ultra_29dof"] is BASE


def test_mjcf_matches_the_config_and_the_base_file():
    armature_attr = re.compile(r'armature="[^"]+"')
    base_text = (ROBOT_DIR / BASE.asset.xml_file).read_text()
    soft_text = (ROBOT_DIR / SOFT.asset.xml_file).read_text()
    assert armature_attr.sub("", base_text) == armature_attr.sub("", soft_text)

    found = dict(re.findall(r'<joint name="([^"]+)"[^>]*?\barmature="([^"]+)"', soft_text))
    assert list(found) == list(SOFT.dof_names)
    for name, value in zip(SOFT.dof_names, SOFT.dof_armature_list):
        assert float(found[name]) == pytest.approx(value, rel=1e-5), name


def test_teacher_preset_changes_the_robot_and_nothing_else_that_trains():
    base = x2_ultra_29dof_wbt_lafan_dance1_fast_sac
    soft = x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains
    assert experiment.DEFAULTS["x2_ultra_29dof_wbt_lafan_dance1_fast_sac_soft_gains"] is soft
    assert _differing_fields(base, soft) == {"training", "algo", "robot"}
    assert _differing_fields(base.training, soft.training) == {"name"}
    assert _differing_fields(base.algo.config, soft.algo.config) == {"offline_dataset_path"}
    assert soft.algo.config.offline_dataset_path != base.algo.config.offline_dataset_path
    assert _differing_fields(base.robot, soft.robot) == {"dof_armature_list", "control", "asset"}
    assert _differing_fields(base.robot.control, soft.robot.control) == {"stiffness", "damping"}
    assert soft.robot.control.action_scale == 1.0
    assert soft.robot.control.action_scales_by_effort_limit_over_p_gain is False
    assert soft.randomization == base.randomization  # action delay randomization stays as it is (off)
