"""Shared helpers: X2 training MJCF + software PD that mirrors holosoma's _compute_torques.

tau = clip(kp*(target - q) - kd*qd, -E, E), applied through qfrc_applied every physics step (200 Hz),
joint armature / frictionloss / damping taken from the MJCF (checked equal to robot.py _X2_MOTOR_PARAMS).
The MJCF's own <motor> actuators are left at ctrl = 0 (their ctrlrange would cap the waist at 24).
"""

import json
import os

import mujoco
import numpy as np

REPO = "/home/cai/holosoma"
XML = f"{REPO}/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
ORIG = f"{REPO}/src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
CAP24 = f"{REPO}/validation/results/x2_largebox_reference_fix/cap24/sub3_largebox_003_mj.npz"
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(f"{HERE}/x2_cfg.json"))
NAMES = CFG["names"]
WP = NAMES.index("waist_pitch_joint")
WR = NAMES.index("waist_roll_joint")
ARM_GEOMS = [
    f"{s}_{p}_collision" for s in ("left", "right") for p in ("shoulder_yaw", "elbow", "wrist_pitch", "hand")
]
FOOT_GEOMS = [f"{s}_foot{i}_collision" for s in ("left", "right") for i in range(1, 8)]


def load_clip(path):
    d = np.load(path)
    assert list(d["joint_names"]) == NAMES
    return d["joint_pos"].astype(np.float64), int(d["fps"][0])


def fastsac_bounds():
    """Target range FastSAC can reach: default +- max(|lo-default|, |hi-default|)."""
    lo, hi, de = (np.array(CFG[k]) for k in ("lo", "hi", "default"))
    r = np.maximum(np.abs(lo - de), np.abs(hi - de))
    return de - r, de + r


def build(fixed_root=None, floor=True, dt=0.005, arm_floor_contact=False, contacts=True, lock_waist_pitch=None):
    """fixed_root: (pos, quat_wxyz) to weld the pelvis to the world (removes the freejoint)."""
    spec = mujoco.MjSpec.from_file(XML)
    spec.option.timestep = dt
    spec.option.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    if not contacts:
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    pel = spec.body("pelvis")
    for k in list(spec.keys):
        spec.delete(k)
    if fixed_root is not None:
        for j in list(pel.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(j)
        pel.pos = np.asarray(fixed_root[0], float)
        pel.quat = np.asarray(fixed_root[1], float)
    if floor:
        # floor: bit 2; robot non-arm geoms: bits 1|2; arm geoms: bit 1 only (no floor contact unless asked)
        g = spec.worldbody.add_geom()
        g.name = "floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [0, 0, 0.05]
        g.contype = 2
        g.conaffinity = 2
        for geom in spec.geoms:
            if geom.name == "floor" or (geom.contype == 0 and geom.conaffinity == 0):
                continue
            if geom.name in ARM_GEOMS and not arm_floor_contact:
                geom.contype, geom.conaffinity = 1, 1
            else:
                geom.contype, geom.conaffinity = 3, 3
    if lock_waist_pitch is not None:
        e = spec.add_equality()
        e.type = mujoco.mjtEq.mjEQ_JOINT
        e.name1 = "waist_pitch_joint"
        e.data[:5] = [lock_waist_pitch, 0, 0, 0, 0]
    m = spec.compile()
    d = mujoco.MjData(m)
    qadr = np.array([m.joint(n).qposadr[0] for n in NAMES])
    vadr = np.array([m.joint(n).dofadr[0] for n in NAMES])
    jid = np.array([m.joint(n).id for n in NAMES])
    return m, d, qadr, vadr, jid


def set_pose(m, d, qadr, frame_qpos, free=True):
    d.qpos[:] = 0
    if free:
        d.qpos[:7] = frame_qpos[:7]
    d.qpos[qadr] = frame_qpos[7:]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def gains(kp_wp=None, kd_wp=None, E_waist=24.0, E_roll=None):
    kp = np.array(CFG["kp"], float)
    kd = np.array(CFG["kd"], float)
    E = np.array(CFG["effort"], float)
    if kp_wp is not None:
        kp[WP] = kp_wp
    if kd_wp is not None:
        kd[WP] = kd_wp
    E[WP] = E_waist
    E[WR] = E_waist if E_roll is None else E_roll
    return kp, kd, E


def pd(d, qadr, vadr, target, kp, kd, E):
    q = d.qpos[qadr]
    qd = d.qvel[vadr]
    raw = kp * (target - q) - kd * qd
    tau = np.clip(raw, -E, E)
    d.qfrc_applied[:] = 0
    d.qfrc_applied[vadr] = tau
    return tau, raw


def dof_constraint_split(m, d, dof, jnt):
    """Generalized force on one dof from (joint-limit rows, frictionloss rows, everything else)."""
    nefc = d.nefc
    if nefc == 0:
        return 0.0, 0.0, 0.0
    J = d.efc_J.reshape(-1, m.nv)[:nefc, dof]
    f = d.efc_force[:nefc]
    t = d.efc_type[:nefc]
    ids = d.efc_id[:nefc]
    lim = (t == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT) & (ids == jnt)
    fri = (t == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF) & (ids == dof)
    c = J * f
    return float(c[lim].sum()), float(c[fri].sum()), float(c[~(lim | fri)].sum())


def torso_lean_deg(m, d):
    R = d.xmat[m.body("torso_link").id].reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def static_gravity_torque(m, d, vadr_wp):
    """Torque the waist-pitch motor must give to hold the current configuration at rest (qvel = 0)."""
    qv = d.qvel.copy()
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    g = float(d.qfrc_bias[vadr_wp])
    d.qvel[:] = qv
    mujoco.mj_forward(m, d)
    return g
