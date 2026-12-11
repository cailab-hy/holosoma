#!/usr/bin/env python3
"""Build AgiBot X2 Ultra (29-DoF) robot assets for holosoma and holosoma_retargeting.

The generated files are committed to the repository; this script documents their
provenance and lets them be regenerated when the upstream robot description changes.

Source (default assumes an ``x2_lab`` checkout next to ``holosoma``):

* MJCF   ``x2_lab/src/x2_lab/assets/data/x2_ultra/x2_ultra.xml`` (capsule-collision model
  "x2t2.5": AgiBot X2 Ultra with the RoboJuDo-Plus collision primitives)
* meshes ``x2_lab/src/x2_lab/assets/data/x2_ultra/meshes/*.STL``
* joint dynamics ``x2_lab/src/x2_lab/assets/data/x2_ultra/x2_sysid_params.yaml``
  (2026-10-16 system identification: joint friction, copied into ``JOINT_DYNAMICS`` below)
* joint armature: AgiBot motor sheet (2026-08-23), ``JOINT_DYNAMICS`` below
* joint velocity limits and pelvis inertial: official ``AgibotTech/agibot_x2_urdf``
  ``X2_URDF-v1.3.0/x2_ultra.urdf`` (nameplate "X2 Ultra"; v1.4.0 is the "X2 Ultra -N"
  hardware with other motors and link masses)
* waist pitch / roll torque limit: AgiBot motor datasheet (``JOINT_EFFORT_LIMITS`` below)

Outputs:

* ``src/holosoma/holosoma/data/robots/x2/{x2_ultra_29dof.urdf, x2_ultra_29dof.xml, meshes/}``
  Training assets. The two head joints are locked (x2_lab policies hold them at zero) and
  the head is merged into ``torso_link``; ``{left,right}_foot_contact_point`` bodies are
  added; actuators are named after their joints; the free joint is unnamed. The URDF is
  generated from the MJCF so IsaacGym / IsaacSim and MuJoCo share one description.
* ``src/holosoma_retargeting/holosoma_retargeting/models/x2/{x2_29dof.urdf, x2_29dof.xml,
  x2_29dof_w_largebox.xml, meshes/}``
  Retargeting assets: foot sticking markers, hand TCP bodies and a ground plane.

Usage::

    python scripts/build_x2_assets.py                         # default source path
    python scripts/build_x2_assets.py --x2-lab-root ~/x2_lab --max-faces 10000

Mesh decimation needs ``open3d``; without it the source meshes are copied unchanged.
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "src/holosoma/holosoma/data/robots/x2"
RETARGET_DIR = REPO_ROOT / "src/holosoma_retargeting/holosoma_retargeting/models/x2"

TRAINING_NAME = "x2_ultra_29dof"
RETARGET_NAME = "x2_29dof"

HEAD_BODIES = ("head_yaw_link", "head_pitch_link")

# Joint dynamics keyed by the joint-name suffix (without "_joint"):
# (armature [kg m^2], Coulomb friction [N m], viscous friction [N m s/rad]).
# Armature is the joint-side value of the AgiBot motor sheet (rotor inertia x gear ratio^2, the
# values of holosoma.config_values.robot.x2_ultra_29dof); friction is from x2_sysid_params.yaml.
_ARMATURE_PF90 = 6.06e-5 * 21.90582**2  # 118 Nm motors
_ARMATURE_PF70 = 2.21e-5 * 20.0**2  # 36 Nm motors
_ARMATURE_PF52 = 8.3e-6 * 19.42856**2  # 24 Nm motors
JOINT_DYNAMICS = (
    # 118 Nm motors (friction measured)
    (("hip_pitch", "hip_roll", "hip_yaw", "knee", "waist_yaw"), (_ARMATURE_PF90, 0.95, 0.35)),
    # 36 Nm motors (friction measured)
    (("ankle_pitch", "shoulder_pitch", "shoulder_roll"), (_ARMATURE_PF70, 0.33, 0.12)),
    # 24 Nm motors (friction measured)
    (("ankle_roll", "shoulder_yaw", "elbow", "wrist_yaw"), (_ARMATURE_PF52, 0.33, 0.12)),
    # Waist pitch / roll friction was not measured (x2_lab borrows 0.010 / 0.40 / 0.20 for a
    # "48 Nm" motor). They are driven by the same 24 Nm motor as the ankle roll (see
    # JOINT_EFFORT_LIMITS), so they take that group's values.
    (("waist_pitch", "waist_roll"), (_ARMATURE_PF52, 0.33, 0.12)),
    # 4.8 Nm motors (estimated, on no motor sheet)
    (("wrist_pitch", "wrist_roll"), (0.001, 0.10, 0.02)),
)

# Torque limits [N m] that replace the x2_lab MJCF value (48 for both joints). The AgiBot motor
# datasheet (2026-08-23, as recorded in meetsitaram/GR00T-WholeBodyControl-X2
# gear_sonic/config/robot_plant/x2_ultra.yaml) gives a 24 Nm motor for waist pitch / roll;
# that project reports policies trained with 36-48 Nm saturating the real waist.
JOINT_EFFORT_LIMITS = ((("waist_pitch", "waist_roll"), 24.0),)

# Joint velocity limits [rad/s] of the official AgiBot URDF v1.3.0 (the x2_lab MJCF has none).
# The official file lists 13.087 for the left ankle pitch and 13.088 for the right one; both
# use 13.088 here.
JOINT_VELOCITY_LIMITS = (
    (("hip_pitch", "hip_roll", "hip_yaw", "knee", "waist_yaw"), 11.936),
    (("ankle_pitch", "waist_pitch", "waist_roll", "shoulder_pitch", "shoulder_roll"), 13.088),
    (("ankle_roll", "shoulder_yaw", "elbow", "wrist_yaw"), 15.077),
    (("wrist_pitch", "wrist_roll"), 4.188),
)

# x2_lab default (standing) pose.
DEFAULT_JOINT_POS = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "shoulder_pitch": 0.2,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "elbow": -0.3,
}
STAND_HEIGHT = 0.66

# The x2_lab MJCF gives the pelvis no <inertial>, so MuJoCo infers one from the pelvis
# collision sphere at density 1000 (1.77 kg, "x2_lab"). The default is the pelvis inertial of
# the official AgiBot URDF v1.3.0 ("official"), the model the other link inertials of the
# x2_lab MJCF come from.
OFFICIAL_PELVIS_INERTIAL = {
    "pos": (-0.001209, -2.3e-05, -0.002011),
    "mass": 3.523487,
    # ixx iyy izz ixy ixz iyz
    "fullinertia": (0.0126, 0.007924, 0.012417, 0.0, 0.000163, -5e-06),
}

# Collider changes versus x2_lab. The source excludes pelvis<->hip_roll and
# elbow<->wrist_pitch contacts with <contact><exclude>, which URDF (PhysX) cannot express.
# These two shapes are shrunk so that those pairs can never touch, and the excludes are
# dropped so that every simulator sees the same contact set.
PELVIS_COLLISION_RADIUS = 0.065  # source: 0.075
WRIST_PITCH_COLLISION_FROMTO = "0 0 -0.02 0 0 0"  # source: 0 0 -0.02 0 0 0.04

# Bottom of the foot capsules (z=-0.0582, radius 0.015) in the ankle-roll frame.
FOOT_CONTACT_POINT_Z = -0.0732

# Foot sticking markers (ankle-roll frame): heel and toe ends of the outer foot capsules,
# and the toe tip, which is also the toe keypoint.
FOOT_MARKERS = (
    (-0.049, 0.03, -0.0582),
    (-0.049, -0.03, -0.0582),
    (0.125, 0.03, -0.0582),
    (0.125, -0.03, -0.0582),
    (0.14, 0.0, -0.05),
)

# Centre of the hand capsule in the wrist-roll frame.
HAND_TCP = (0.0, 0.0, -0.11)

URDF_MATERIALS = {
    "0.298039 0.298039 0.298039 1": "dark_grey",
    "1 1 1 1": "white",
    "1 0.5 0 1": "orange",
    "0.3 0.3 0.3 1": "grey",
    "0.898039 0.917647 0.929412 1": "silver",
    "0.866667 0.866667 0.890196 1": "light_grey",
    "0.2 0.2 0.2 1": "black",
    "0.647059 0.619608 0.588235 1": "sensor",
    "0.5 0.5 0.5 1": "default_grey",
}


def _fmt(values) -> str:
    return " ".join(f"{float(v) + 0.0:.9g}" for v in values)  # "+ 0.0" turns -0.0 into 0


def _floats(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()])


def _write_xml(tree: ET.ElementTree, path: Path) -> None:
    ET.indent(tree, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def _lookup(table, joint_name: str):
    stem = joint_name[: -len("_joint")]
    for suffixes, value in table:
        if any(stem.endswith(suffix) for suffix in suffixes):
            return value
    raise KeyError(joint_name)


def _default_joint_pos(joint_name: str) -> float:
    stem = joint_name[: -len("_joint")]
    for key, value in DEFAULT_JOINT_POS.items():
        if stem == key or stem.endswith("_" + key):
            return value
    return 0.0


def _quat_to_mat(quat) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=float) / math.sqrt(sum(float(v) ** 2 for v in quat))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_rpy(mat: np.ndarray) -> tuple[float, float, float]:
    """URDF fixed-axis roll/pitch/yaw of ``mat = Rz(yaw) Ry(pitch) Rx(roll)``."""
    pitch = -math.asin(max(-1.0, min(1.0, mat[2, 0])))
    roll = math.atan2(mat[2, 1], mat[2, 2])
    yaw = math.atan2(mat[1, 0], mat[0, 0])
    return roll, pitch, yaw


def _frame(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    if element.get("euler") is not None:
        raise ValueError(f"unexpected euler attribute on {element.tag} {element.get('name')}")
    pos = _floats(element.get("pos", "0 0 0"))
    mat = _quat_to_mat(_floats(element.get("quat", "1 0 0 0")))
    return pos, mat


def _inertial(body: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia tensor about the centre of mass, in the body frame."""
    inertial = body.find("inertial")
    mass = float(inertial.get("mass"))
    com = _floats(inertial.get("pos", "0 0 0"))
    if inertial.get("fullinertia") is not None:
        ixx, iyy, izz, ixy, ixz, iyz = _floats(inertial.get("fullinertia"))
        tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    else:
        mat = _quat_to_mat(_floats(inertial.get("quat", "1 0 0 0")))
        tensor = mat @ np.diag(_floats(inertial.get("diaginertia"))) @ mat.T
    return mass, com, tensor


def _full_inertia(tensor: np.ndarray) -> str:
    return _fmt([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]])


def _geom_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    """Geom attributes of every default class, with parent classes resolved."""
    resolved: dict[str, dict[str, str]] = {}

    def visit(default: ET.Element, inherited: dict[str, str]) -> None:
        attrs = dict(inherited)
        geom = default.find("geom")
        if geom is not None:
            attrs.update(geom.attrib)
        if default.get("class") is not None:
            resolved[default.get("class")] = attrs
        for child in default.findall("default"):
            visit(child, attrs)

    visit(root.find("default"), {})
    return resolved


def _hinge_joints(root: ET.Element) -> list[ET.Element]:
    return [joint for joint in root.find("worldbody").iter("joint") if joint.get("type", "hinge") == "hinge"]


# --------------------------------------------------------------------------------------
# Training MJCF
# --------------------------------------------------------------------------------------


def _fuse_head_into_torso(worldbody: ET.Element) -> None:
    """Lock the head joints and merge ``head_yaw_link`` / ``head_pitch_link`` into ``torso_link``.

    x2_lab policies control 29 joints and hold the head at zero. Merging the head keeps the
    body list identical across IsaacGym, IsaacSim (``collapse_fixed_joints=True``) and MuJoCo.
    """
    torso = worldbody.find(".//body[@name='torso_link']")
    parts = [(_inertial(torso), np.zeros(3))]
    moved: list[ET.Element] = []

    parent, offset = torso, np.zeros(3)
    for name in HEAD_BODIES:
        body = parent.find(f"body[@name='{name}']")
        if body is None:
            raise ValueError(f"missing {name} under {parent.get('name')}")
        pos, mat = _frame(body)
        if not np.allclose(mat, np.eye(3)):
            raise ValueError(f"{name} is expected to be axis-aligned with torso_link")
        offset = offset + pos
        parts.append((_inertial(body), offset))
        for child in body:
            if child.tag in ("geom", "site"):
                child.set("pos", _fmt(offset + _floats(child.get("pos", "0 0 0"))))
                moved.append(child)
        parent = body
    torso.remove(torso.find(f"body[@name='{HEAD_BODIES[0]}']"))

    first_child_body = list(torso).index(torso.find("body"))
    for index, child in enumerate(moved):
        torso.insert(first_child_body + index, child)

    mass = sum(part[0][0] for part in parts)
    com = sum(part[0][0] * (part[1] + part[0][1]) for part in parts) / mass
    tensor = np.zeros((3, 3))
    for (part_mass, part_com, part_tensor), part_offset in parts:
        d = part_offset + part_com - com
        tensor += part_tensor + part_mass * (float(d @ d) * np.eye(3) - np.outer(d, d))
    inertial = torso.find("inertial")
    inertial.attrib.clear()
    inertial.attrib.update(pos=_fmt(com), mass=f"{mass:.9g}", fullinertia=_full_inertia(tensor))


def build_training_mjcf(src: Path, pelvis_inertial: str) -> ET.ElementTree:
    tree = ET.parse(src)  # noqa: S314
    root = tree.getroot()
    root.set("model", TRAINING_NAME)

    # Header: same conventions as the other holosoma robots.
    for tag in ("compiler", "option", "statistic", "visual", "sensor", "keyframe", "contact"):
        for element in root.findall(tag):
            root.remove(element)
    for asset in root.findall("asset"):
        if asset.find("mesh") is None:  # scene textures / ground material
            root.remove(asset)
    header = [
        ET.Element("compiler", angle="radian", meshdir="meshes/", autolimits="true"),
        ET.Element("option", timestep="0.002", integrator="implicitfast", solver="Newton"),
        ET.Element("size", nconmax="500", njmax="2000"),
        ET.Element("visual"),
    ]
    ET.SubElement(header[-1], "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3", specular="0.1 0.1 0.1")
    ET.SubElement(header[-1], "rgba", haze="0.15 0.25 0.35 1")
    for index, element in enumerate(header):
        root.insert(index, element)

    # Joint dynamics are written per joint from the system identification; the vendor
    # default (armature 0.03, frictionloss 0.3 on every joint) is not a measurement.
    root.find("default/default[@class='x2']/joint").attrib.update(damping="0", armature="0", frictionloss="0")

    worldbody = root.find("worldbody")
    pelvis = worldbody.find("body[@name='pelvis']")
    pelvis.attrib.pop("euler")
    pelvis.set("pos", f"0 0 {STAND_HEIGHT:g}")
    # holosoma's G1/T1/K1 models use an unnamed free joint; keep the same convention.
    pelvis.find("freejoint").attrib.pop("name", None)

    pelvis_sphere = pelvis.find("geom[@name='pelvis_collision']")
    if pelvis_inertial == "official":
        inertial = ET.Element(
            "inertial",
            pos=_fmt(OFFICIAL_PELVIS_INERTIAL["pos"]),
            mass=f"{OFFICIAL_PELVIS_INERTIAL['mass']:.9g}",
            fullinertia=_fmt(OFFICIAL_PELVIS_INERTIAL["fullinertia"]),
        )
    else:
        radius = float(pelvis_sphere.get("size"))
        mass = 1000.0 * 4.0 / 3.0 * math.pi * radius**3
        inertial = ET.Element(
            "inertial",
            pos=pelvis_sphere.get("pos", "0 0 0"),
            mass=f"{mass:.9g}",
            diaginertia=_fmt([0.4 * mass * radius**2] * 3),
        )
    pelvis.insert(1, inertial)
    pelvis.insert(2, ET.Element("site", name="imu", size="0.01", pos="0 0 0"))

    _fuse_head_into_torso(worldbody)

    pelvis_sphere.set("size", f"{PELVIS_COLLISION_RADIUS:g}")
    for side in ("left", "right"):
        worldbody.find(f".//geom[@name='{side}_wrist_pitch_collision']").set("fromto", WRIST_PITCH_COLLISION_FROMTO)

        ankle = worldbody.find(f".//body[@name='{side}_ankle_roll_link']")
        contact = ET.SubElement(ankle, "body", name=f"{side}_foot_contact_point", pos=f"0 0 {FOOT_CONTACT_POINT_Z}")
        ET.SubElement(contact, "inertial", pos="0 0 0", mass="0.001", diaginertia="0.000001 0.000001 0.000001")

    joints = _hinge_joints(root)
    effort_limits = {}
    for joint in joints:
        armature, friction, viscous = _lookup(JOINT_DYNAMICS, joint.get("name"))
        joint.attrib.pop("pos", None)
        joint.attrib.update(armature=f"{armature:g}", frictionloss=f"{friction:g}", damping=f"{viscous:g}")
        if any(key in joint.get("name") for keys, _ in JOINT_EFFORT_LIMITS for key in keys):
            effort = _lookup(JOINT_EFFORT_LIMITS, joint.get("name"))
            joint.set("actuatorfrcrange", f"{-effort:g} {effort:g}")
            effort_limits[joint.get("name")] = effort

    # holosoma's MuJoCo backend resolves actuators by joint name.
    actuator = root.find("actuator")
    joint_names = [joint.get("name") for joint in joints]
    for motor in list(actuator):
        if motor.get("joint") not in joint_names:
            actuator.remove(motor)
            continue
        motor.attrib.pop("class", None)
        motor.set("name", motor.get("joint"))
        if motor.get("joint") in effort_limits:
            effort = effort_limits[motor.get("joint")]
            motor.set("ctrlrange", f"{-effort:g} {effort:g}")
    if [motor.get("joint") for motor in actuator] != joint_names:
        raise ValueError("actuator order does not match the joint order")

    used_meshes = {geom.get("mesh") for geom in worldbody.iter("geom") if geom.get("mesh") is not None}
    asset = root.find("asset")
    for mesh in list(asset):
        if mesh.get("name") not in used_meshes:
            asset.remove(mesh)

    qpos = [0.0, 0.0, STAND_HEIGHT, 1.0, 0.0, 0.0, 0.0] + [_default_joint_pos(name) for name in joint_names]
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="home", qpos=" ".join(f"{v:g}" for v in qpos))
    return tree


# --------------------------------------------------------------------------------------
# URDF (generated from the training MJCF)
# --------------------------------------------------------------------------------------


def _urdf_origin(parent: ET.Element, pos, mat: np.ndarray | None = None) -> None:
    rpy = (0.0, 0.0, 0.0) if mat is None else _mat_to_rpy(mat)
    ET.SubElement(parent, "origin", xyz=_fmt(pos), rpy=_fmt(rpy))


def _urdf_link(body: ET.Element, geom_defaults, mesh_files: dict[str, str], materials: dict[str, str]) -> ET.Element:
    link = ET.Element("link", name=body.get("name"))

    mass, com, tensor = _inertial(body)
    inertial = ET.SubElement(link, "inertial")
    _urdf_origin(inertial, com)
    ET.SubElement(inertial, "mass", value=f"{mass:.9g}")
    ET.SubElement(
        inertial,
        "inertia",
        ixx=f"{tensor[0, 0]:.9g}",
        ixy=f"{tensor[0, 1]:.9g}",
        ixz=f"{tensor[0, 2]:.9g}",
        iyy=f"{tensor[1, 1]:.9g}",
        iyz=f"{tensor[1, 2]:.9g}",
        izz=f"{tensor[2, 2]:.9g}",
    )

    geoms = [(geom, {**geom_defaults.get(geom.get("class"), {}), **geom.attrib}) for geom in body.findall("geom")]
    for geom, attrs in geoms:
        if attrs.get("type") != "mesh":
            continue
        visual = ET.SubElement(link, "visual")
        pos, mat = _frame(geom)
        _urdf_origin(visual, pos, mat)
        ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename="meshes/" + mesh_files[attrs["mesh"]])
        rgba = attrs.get("rgba", "0.5 0.5 0.5 1")
        ET.SubElement(visual, "material", name=materials.setdefault(rgba, f"color_{len(materials)}"))

    for geom, attrs in geoms:
        if attrs.get("type") == "mesh":
            continue
        collision = ET.SubElement(link, "collision", name=attrs["name"])
        radius = float(attrs["size"].split()[0])
        if attrs["type"] == "sphere":
            _urdf_origin(collision, _floats(attrs.get("pos", "0 0 0")))
            ET.SubElement(ET.SubElement(collision, "geometry"), "sphere", radius=f"{radius:g}")
        elif attrs["type"] == "capsule":
            # MuJoCo capsule (segment + radius) -> URDF cylinder along the segment; the
            # simulators replace cylinders with capsules (replace_cylinder_with_capsule).
            fromto = _floats(attrs["fromto"])
            start, end = fromto[:3], fromto[3:]
            length = math.sqrt(float((end - start) @ (end - start)))
            direction = (end - start) / length
            pitch = math.acos(max(-1.0, min(1.0, direction[2])))
            yaw = math.atan2(direction[1], direction[0]) if abs(direction[2]) < 1.0 - 1e-12 else 0.0
            ET.SubElement(collision, "origin", xyz=_fmt((start + end) / 2), rpy=_fmt((0.0, pitch, yaw)))
            ET.SubElement(
                ET.SubElement(collision, "geometry"), "cylinder", radius=f"{radius:g}", length=f"{length:.9g}"
            )
        else:
            raise ValueError(f"unsupported collision geom type {attrs['type']!r} on {body.get('name')}")
    return link


def _contact_point_link(name: str) -> ET.Element:
    link = ET.Element("link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="0.001")
    ET.SubElement(inertial, "inertia", ixx="0.000001", ixy="0", ixz="0", iyy="0.000001", iyz="0", izz="0.000001")
    # Invisible visual: IsaacLab's USD converter expects a visual prim on every link.
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "box", size="0.001 0.001 0.001")
    material = ET.SubElement(visual, "material", name="invisible")
    ET.SubElement(material, "color", rgba="0 0 0 0")
    return link


def build_urdf(mjcf: ET.ElementTree, name: str) -> ET.ElementTree:
    root = mjcf.getroot()
    geom_defaults = _geom_defaults(root)
    mesh_files = {mesh.get("name"): mesh.get("file") for mesh in root.find("asset").iter("mesh")}
    effort = {motor.get("joint"): float(motor.get("ctrlrange").split()[1]) for motor in root.find("actuator")}
    materials = dict(URDF_MATERIALS)

    robot = ET.Element("robot", name=name)
    elements: list[ET.Element] = []

    def visit(body: ET.Element, parent: ET.Element | None) -> None:
        # Joint first, then its child link, depth first: the body order (DFS over the URDF
        # tree) then matches the MJCF body order and RobotConfig.body_names.
        if parent is not None:
            pos, mat = _frame(body)
            hinge = body.find("joint")
            if hinge is None:
                joint = ET.Element("joint", name=body.get("name"), type="fixed", dont_collapse="true")
            else:
                joint = ET.Element("joint", name=hinge.get("name"), type="revolute")
            ET.SubElement(joint, "parent", link=parent.get("name"))
            ET.SubElement(joint, "child", link=body.get("name"))
            _urdf_origin(joint, pos, mat)
            if hinge is not None:
                lower, upper = hinge.get("range").split()
                ET.SubElement(joint, "axis", xyz=hinge.get("axis"))
                ET.SubElement(
                    joint,
                    "limit",
                    lower=lower,
                    upper=upper,
                    effort=f"{effort[hinge.get('name')]:g}",
                    velocity=f"{_lookup(JOINT_VELOCITY_LIMITS, hinge.get('name')):.9g}",
                )
                # Read by IsaacGym; IsaacSim takes joint friction from RobotConfig instead.
                ET.SubElement(joint, "dynamics", damping=hinge.get("damping"), friction=hinge.get("frictionloss"))
            elements.append(joint)
        if body.get("name").endswith("_foot_contact_point"):
            elements.append(_contact_point_link(body.get("name")))
        else:
            elements.append(_urdf_link(body, geom_defaults, mesh_files, materials))
        for child in body.findall("body"):
            visit(child, body)

    visit(root.find("worldbody/body"), None)

    used = {material.get("name") for element in elements for material in element.iter("material")}
    for rgba, material_name in materials.items():
        if material_name in used:
            ET.SubElement(ET.SubElement(robot, "material", name=material_name), "color", rgba=rgba)
    robot.extend(elements)
    return ET.ElementTree(robot)


# --------------------------------------------------------------------------------------
# Retargeting MJCF
# --------------------------------------------------------------------------------------


def _add_marker(parent: ET.Element, name: str, xyz) -> None:
    body = ET.SubElement(parent, "body", name=name, pos=_fmt(xyz))
    ET.SubElement(
        body,
        "geom",
        type="sphere",
        size="0.005",
        contype="0",
        conaffinity="0",
        group="3",
        rgba="0.2 0.8 0.2 0.35",
        mass="0.0001",
    )


def build_retarget_mjcf(training: ET.ElementTree) -> tuple[ET.ElementTree, ET.ElementTree]:
    tree = copy.deepcopy(training)
    root = tree.getroot()
    root.set("model", RETARGET_NAME)
    root.find("compiler").set("meshdir", "meshes")
    # The keyframe is sized for the robot alone and would not fit the object variant.
    root.remove(root.find("keyframe"))
    worldbody = root.find("worldbody")

    ET.SubElement(
        worldbody, "geom", name="ground", type="plane", size="10 10 0.1", pos="0 0 0", contype="1", conaffinity="1"
    )
    for side in ("left", "right"):
        ankle = worldbody.find(f".//body[@name='{side}_ankle_roll_link']")
        for index, xyz in enumerate(FOOT_MARKERS, start=1):
            _add_marker(ankle, f"{side}_foot_contact_{index}", xyz)
        _add_marker(ankle, f"{side}_foot_front", FOOT_MARKERS[-1])
        _add_marker(worldbody.find(f".//body[@name='{side}_wrist_roll_link']"), f"{side}_hand_tcp", HAND_TCP)

    # Scene variant with the shared largebox asset (same layout as models/g1/g1_29dof_w_largebox.xml).
    with_box = copy.deepcopy(tree)
    box_root = with_box.getroot()
    ET.SubElement(
        box_root.find("asset"), "mesh", name="largebox_mesh", file="../../largebox/largebox.obj", scale="1 1 1"
    )
    box = ET.SubElement(box_root.find("worldbody"), "body", name="largebox_link", pos="0 0 0")
    ET.SubElement(box, "freejoint")
    ET.SubElement(box, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.002 0.002 0.002")
    ET.SubElement(
        box,
        "geom",
        name="largebox",
        type="mesh",
        mesh="largebox_mesh",
        friction="0.9 0.005 0.0001",
        rgba="0.65 0.45 0.25 0.65",
        contype="1",
        conaffinity="1",
    )
    return tree, with_box


# --------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------


def export_meshes(src_dir: Path, dst_dirs: list[Path], files: list[str], max_faces: int) -> None:
    """Copy the referenced meshes, decimated to ``max_faces`` triangles when open3d is available."""
    o3d = None
    if max_faces > 0:
        try:
            import open3d as o3d  # noqa: PLC0415
        except ImportError:
            print("open3d not available: meshes are copied without decimation")

    first, others = dst_dirs[0], dst_dirs[1:]
    first.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in files:
        src, dst = src_dir / name, first / name
        if not src.exists():
            raise FileNotFoundError(src)
        if o3d is None:
            shutil.copy2(src, dst)
        else:
            mesh = o3d.io.read_triangle_mesh(str(src))
            mesh.remove_duplicated_vertices()
            mesh.remove_degenerate_triangles()
            if len(mesh.triangles) > max_faces:
                mesh = mesh.simplify_quadric_decimation(max_faces)
            mesh.compute_triangle_normals()
            if not o3d.io.write_triangle_mesh(str(dst), mesh):
                raise RuntimeError(f"failed to write {dst}")
        total += dst.stat().st_size
        for other in others:
            other.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, other / name)
    for dst_dir in dst_dirs:
        print(f"wrote {len(files)} meshes ({total / 1e6:.1f} MB) -> {dst_dir.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--x2-lab-root", type=Path, default=REPO_ROOT.parent / "x2_lab")
    parser.add_argument("--x2-mjcf", type=Path, default=None)
    parser.add_argument("--x2-meshes", type=Path, default=None)
    parser.add_argument(
        "--pelvis-inertial",
        choices=("x2_lab", "official"),
        default="official",
        help="official: AgiBot URDF v1.3.0 pelvis inertial (3.52 kg); "
        "x2_lab: inertia MuJoCo infers from the pelvis collision sphere in the x2_lab model (1.77 kg)",
    )
    parser.add_argument("--max-faces", type=int, default=10000, help="triangles per mesh (0 = copy unchanged)")
    parser.add_argument("--skip-meshes", action="store_true")
    args = parser.parse_args()

    description = args.x2_lab_root / "src/x2_lab/assets/data/x2_ultra"
    x2_mjcf = args.x2_mjcf or description / "x2_ultra.xml"
    x2_meshes = args.x2_meshes or description / "meshes"
    for path in (x2_mjcf, x2_meshes):
        if not path.exists():
            raise FileNotFoundError(path)

    training = build_training_mjcf(x2_mjcf, args.pelvis_inertial)
    _write_xml(training, TRAINING_DIR / f"{TRAINING_NAME}.xml")
    _write_xml(build_urdf(training, TRAINING_NAME), TRAINING_DIR / f"{TRAINING_NAME}.urdf")

    retarget, retarget_with_box = build_retarget_mjcf(training)
    _write_xml(retarget, RETARGET_DIR / f"{RETARGET_NAME}.xml")
    _write_xml(retarget_with_box, RETARGET_DIR / f"{RETARGET_NAME}_w_largebox.xml")
    _write_xml(build_urdf(training, RETARGET_NAME), RETARGET_DIR / f"{RETARGET_NAME}.urdf")

    if not args.skip_meshes:
        files = sorted({mesh.get("file") for mesh in training.getroot().find("asset").iter("mesh")})
        export_meshes(x2_meshes, [TRAINING_DIR / "meshes", RETARGET_DIR / "meshes"], files, args.max_faces)


if __name__ == "__main__":
    main()
