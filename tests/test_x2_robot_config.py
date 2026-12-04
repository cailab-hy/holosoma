"""Consistency checks for the AgiBot X2 Ultra robot config and assets."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from holosoma.config_values.robot import DEFAULTS, x2_ultra_29dof

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO_ROOT / "src/holosoma/holosoma/data/robots/x2"
RETARGET_DIR = REPO_ROOT / "src/holosoma_retargeting/holosoma_retargeting/models/x2"


def _urdf_joints(urdf: Path) -> list[ET.Element]:
    return ET.parse(urdf).getroot().findall("joint")  # noqa: S314


def _urdf_body_order(urdf: Path) -> list[str]:
    """Depth-first link order with fixed joints collapsed unless dont_collapse is set."""
    root = ET.parse(urdf).getroot()  # noqa: S314
    joints = root.findall("joint")
    children: dict[str, list[tuple[ET.Element, str]]] = {}
    child_links = set()
    for joint in joints:
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        children.setdefault(parent, []).append((joint, child))
        child_links.add(child)
    roots = [link.get("name") for link in root.findall("link") if link.get("name") not in child_links]
    assert len(roots) == 1, roots

    order: list[str] = []

    def visit(link: str, keep: bool) -> None:
        if keep:
            order.append(link)
        for joint, child in children.get(link, []):
            collapsed = joint.get("type") == "fixed" and joint.get("dont_collapse", "false") != "true"
            visit(child, not collapsed)

    visit(roots[0], True)
    return order


def test_x2_registered_in_defaults():
    assert DEFAULTS["x2_ultra_29dof"] is x2_ultra_29dof
    assert x2_ultra_29dof.asset.robot_type == "x2_ultra_29dof"


def test_x2_dof_lists_have_29_entries():
    n = 29
    assert x2_ultra_29dof.dof_obs_size == n
    assert x2_ultra_29dof.actions_dim == n
    assert len(x2_ultra_29dof.dof_names) == n
    for name in (
        "dof_pos_lower_limit_list",
        "dof_pos_upper_limit_list",
        "dof_vel_limit_list",
        "dof_effort_limit_list",
        "dof_armature_list",
        "dof_joint_friction_list",
        "dof_joint_dynamic_friction_list",
        "dof_joint_viscous_friction_list",
    ):
        assert len(getattr(x2_ultra_29dof, name)) == n, name
    assert set(x2_ultra_29dof.upper_dof_names) | set(x2_ultra_29dof.lower_dof_names) == set(x2_ultra_29dof.dof_names)
    assert not set(x2_ultra_29dof.upper_dof_names) & set(x2_ultra_29dof.lower_dof_names)
    assert set(x2_ultra_29dof.symmetry_joint_names) == set(x2_ultra_29dof.dof_names)
    assert set(x2_ultra_29dof.flip_sign_joint_names) <= set(x2_ultra_29dof.dof_names)
    assert set(x2_ultra_29dof.init_state.default_joint_angles) == set(x2_ultra_29dof.dof_names)


def test_x2_limits_match_urdf():
    joints = {j.get("name"): j for j in _urdf_joints(ROBOT_DIR / "x2_ultra_29dof.urdf") if j.get("type") == "revolute"}
    assert list(joints) == x2_ultra_29dof.dof_names
    for i, name in enumerate(x2_ultra_29dof.dof_names):
        limit = joints[name].find("limit")
        assert math.isclose(float(limit.get("lower")), x2_ultra_29dof.dof_pos_lower_limit_list[i], abs_tol=1e-4), name
        assert math.isclose(float(limit.get("upper")), x2_ultra_29dof.dof_pos_upper_limit_list[i], abs_tol=1e-4), name
        assert math.isclose(float(limit.get("effort")), x2_ultra_29dof.dof_effort_limit_list[i], abs_tol=0.1), name
        assert math.isclose(float(limit.get("velocity")), x2_ultra_29dof.dof_vel_limit_list[i], abs_tol=0.1), name


def test_x2_body_names_match_urdf_tree():
    assert _urdf_body_order(ROBOT_DIR / "x2_ultra_29dof.urdf") == x2_ultra_29dof.body_names
    assert x2_ultra_29dof.num_bodies == len(x2_ultra_29dof.body_names)
    for key_body in x2_ultra_29dof.key_bodies:
        assert key_body in x2_ultra_29dof.body_names
    assert x2_ultra_29dof.torso_name in x2_ultra_29dof.body_names
    assert sum(x2_ultra_29dof.foot_body_name in b for b in x2_ultra_29dof.body_names) == x2_ultra_29dof.num_feet
    assert sum(x2_ultra_29dof.foot_height_name in b for b in x2_ultra_29dof.body_names) == x2_ultra_29dof.num_feet


def test_x2_pd_gain_keys_match_each_dof_once():
    for dof in x2_ultra_29dof.dof_names:
        short = dof.replace("_joint", "")
        matches = [key for key in x2_ultra_29dof.control.stiffness if key in short]
        assert len(matches) == 1, (dof, matches)
        assert matches[0] in x2_ultra_29dof.control.damping


def test_x2_action_scale_matches_x2_lab_formula():
    # x2_lab X2_TRACKING_ACTION_SCALE: scale = 0.25 * effort_limit / stiffness per joint
    assert x2_ultra_29dof.control.action_scales_by_effort_limit_over_p_gain
    assert x2_ultra_29dof.control.action_scale == 0.25


def test_x2_joint_friction_model_is_consistent():
    # PhysX requires dynamic friction <= static friction; both carry the identified Coulomb torque.
    assert x2_ultra_29dof.dof_joint_dynamic_friction_list == x2_ultra_29dof.dof_joint_friction_list
    joints = {j.get("name"): j for j in _urdf_joints(ROBOT_DIR / "x2_ultra_29dof.urdf") if j.get("type") == "revolute"}
    for i, name in enumerate(x2_ultra_29dof.dof_names):
        dynamics = joints[name].find("dynamics")
        assert math.isclose(float(dynamics.get("friction")), x2_ultra_29dof.dof_joint_friction_list[i]), name
        assert math.isclose(float(dynamics.get("damping")), x2_ultra_29dof.dof_joint_viscous_friction_list[i]), name


def test_x2_urdf_velocity_limits_are_exact():
    # IsaacGym asserts that the URDF velocity limits equal dof_vel_limit_list.
    joints = {j.get("name"): j for j in _urdf_joints(ROBOT_DIR / "x2_ultra_29dof.urdf") if j.get("type") == "revolute"}
    for i, name in enumerate(x2_ultra_29dof.dof_names):
        assert float(joints[name].find("limit").get("velocity")) == x2_ultra_29dof.dof_vel_limit_list[i], name


def test_x2_wbt_presets_are_registered_and_track_robot_bodies():
    from holosoma.config_values.experiment import DEFAULTS as EXP_DEFAULTS

    for prefix in ("x2_ultra_29dof_wbt", "x2_ultra_29dof_wbt_lafan_dance1", "x2_ultra_29dof_wbt_lafan_kick2"):
        for suffix in ("", "_fast_sac", "_fast_sac_episode_data", "_cql", "_aw_cql", "_iql", "_bc", "_td3_bc"):
            exp = EXP_DEFAULTS[prefix + suffix]
            assert exp.robot.asset.robot_type == "x2_ultra_29dof"
            assert exp.robot.asset.enable_self_collisions
            motion = exp.command.setup_terms["motion_command"].params["motion_config"]
            assert "motions/x2_ultra_29dof/" in motion.motion_file
            assert (REPO_ROOT / "src/holosoma" / motion.motion_file).is_file(), motion.motion_file
            tracked = [*motion.body_names_to_track, *motion.body_name_ref, *motion.ankle_body_names]
            assert set(tracked) | set(motion.wrist_body_names) <= set(x2_ultra_29dof.body_names)
            bad_tracking = exp.termination.terms["bad_tracking"].params
            assert set(bad_tracking["body_names_to_track"]) <= set(x2_ultra_29dof.body_names)
            assert set(bad_tracking["bad_motion_body_pos_body_names"]) <= set(x2_ultra_29dof.body_names)


@pytest.mark.parametrize("xml_name", ["x2_ultra_29dof.xml"])
def test_x2_mujoco_training_model_matches_config(xml_name):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / xml_name))
    bodies = [model.body(i).name for i in range(model.nbody)]
    assert bodies[0] == "world"
    assert bodies[1:] == x2_ultra_29dof.body_names
    joints = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    assert joints == x2_ultra_29dof.dof_names
    actuators = [model.actuator(i).name for i in range(model.nu)]
    assert actuators == x2_ultra_29dof.dof_names
    hinge_dofs = [model.jnt_dofadr[i] for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    for i, dof in enumerate(hinge_dofs):
        name = x2_ultra_29dof.dof_names[i]
        assert math.isclose(model.dof_armature[dof], x2_ultra_29dof.dof_armature_list[i]), name
        assert math.isclose(model.dof_frictionloss[dof], x2_ultra_29dof.dof_joint_friction_list[i]), name
        assert math.isclose(model.dof_damping[dof], x2_ultra_29dof.dof_joint_viscous_friction_list[i]), name
        assert math.isclose(model.actuator_ctrlrange[i, 1], x2_ultra_29dof.dof_effort_limit_list[i]), name
    home = model.key("home").qpos
    assert list(home[7:]) == pytest.approx(
        [x2_ultra_29dof.init_state.default_joint_angles[name] for name in x2_ultra_29dof.dof_names]
    )
    assert home[2] == pytest.approx(x2_ultra_29dof.init_state.pos[2])


def test_x2_retargeting_models_load():
    mujoco = pytest.importorskip("mujoco")
    for name in ("x2_29dof.xml", "x2_29dof_w_largebox.xml"):
        model = mujoco.MjModel.from_xml_path(str(RETARGET_DIR / name))
        names = {model.body(i).name for i in range(model.nbody)}
        for side in ("left", "right"):
            assert f"{side}_hand_tcp" in names
            assert f"{side}_foot_front" in names
            assert {f"{side}_foot_contact_{i}" for i in range(1, 6)} <= names
        joints = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
        assert joints == x2_ultra_29dof.dof_names
    assert model.nq == 7 + 29 + 7  # largebox variant
