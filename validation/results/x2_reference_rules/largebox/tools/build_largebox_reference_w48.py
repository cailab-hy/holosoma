#!/usr/bin/env python3
"""X2 largebox reference (sub3_largebox_003) with the two stoops made feasible for the X2 waist motor.

Problem. The retarget bends the X2 trunk to 77-94 deg twice (stoop 1 ~ frames 0-104, stoop 2 ~ frames 210-324) with
waist_pitch on its stop (0.314 rad). Holding that needs a static gravity torque of ~41 Nm on waist_pitch_joint, while the
24 Nm waist motor under the soft PD gains (kp 40, kd 5, PD target within +-0.314) gives at most ~24 Nm, so a tracking
policy props itself up with its hands on the floor. The gains stay; this script edits the reference, as little as needed.

Edit ("lean back"): per frame, the torso is turned back about its lateral axis by the smallest angle that brings the
static waist-pitch torque under --cap minus --load-margin and keeps the perfect-tracking dynamics feasible; legs and feet
stay where they are, the arms reach for the original hand positions.
  Trunk   The torso is turned back by theta = phi + c * delta about its lateral axis (horizontal, perpendicular to the
          spine): a pure pitch, so the lean drops by exactly theta, with no side bend and the chest keeping its heading.
          delta = 1.8 deg is the waist_pitch change from the clip's 0.314 rad (its stop) to the soft band
          0.9 x 0.314 = 0.2826 rad, where waist_pitch is held in every edited frame. The pelvis pitches back about its
          own hip axis (the line through both hip-pitch joints) by whatever the waist does not take, so the legs below
          the hip-pitch joints do not move at all (hip pitch += psi); waist yaw and roll are re-solved in closed form
          so that the torso gets exactly that orientation. c = 1 inside the stoops. Next to the kept carry frames the
          waist_pitch change of delta has to happen between two frames: the clip holds waist_pitch >= 0.3056 rad in
          every frame, the frames next to the protected carry 115-195 cannot change without changing its converter
          velocities, and an edited frame must stay <= 0.2826, so a one-frame step of >= 0.023 rad is forced at each
          edited/kept boundary (its waist_pitch second difference is >= 78.5 rad/s2 wherever the boundary is put and
          its third difference >= 3500 rad/s3, against 25.3 / 1474 anywhere in the clip; the builder prints the
          second-difference bound at each boundary next to the built value; holding the edited side flat at 0.2826
          attains it). c blends
          (C2, --step-blend frames) to a torso share s at the edited frame next to a kept one, so that the step is
          split between the torso (s * delta) and the pelvis ((1 - s) * delta, as hip pitch). The boundaries sit at
          112|113 and 197|198 (--keep 113 197) with s = 0.3 and 0.5: there no joint other than waist_pitch and no
          tracked body's stored velocity gets an acceleration, jerk or step beyond the clip's own maximum, and the
          torso / pelvis angular accelerations stay below the clip's own peaks. (At 113|114 the clip's left hip pitch
          already jerks at 92 % of its maximum; at 197|198 a smaller torso share puts the stored torso angular
          velocity step over the clip's maximum, because the converter writes the world-frame root rate into the
          local free-joint slot.) --wp-release N instead ramps waist_pitch back to the clip value over N frames: no
          step at all, but those frames break the 0.2826 band of the acceptance spec.
          phi_min(t) is the smallest angle with the static waist-pitch gravity torque (training MJCF, contacts off, arms
          as below) <= --cap minus --load-margin and, in the frames the edit is meant to fix (original load over the
          cap), the static CoM >= --com-margin inside the support hull of the sole capsules. The pelvis is not moved:
          the clip keeps the ankle-roll joints on their stops through most of both stoops, so a pelvis shift with the
          feet held exactly is not possible there.
  Feet    Unchanged, except where the clip's own feet come closer than --leg-clearance in an edited frame (stoop 2
          starts with the sole capsules 1.2 mm apart): there both feet move outwards along their lateral axes by e/2,
          a few mm (inside the 5 mm stance-foot tolerance), held over the frames that need it with C2 ramps; the legs
          are then re-solved by 6-D IK (root fixed).
  Arms    Shoulder pitch, shoulder roll and elbow are re-solved per frame (3-DoF position IK, least squares: hand
          capsule centre to target, plus --arm-reg x the change of the three angles, hinge penalties) so that the hand
          comes close to its ORIGINAL world position with every elbow/wrist/hand capsule >= --floor-clearance above the
          floor and >= --self-clearance from the legs, pelvis, torso and the other arm; shoulder yaw and the wrist keep
          their angles. The hand target blends from "arm joints unchanged" to "original world position" with
          w = 1 - exp(-(phi/phi_w)^2), and the arm offsets are smoothed over time (Gaussian, --arm-smooth frames).
Schedule: phi(t) >= phi_min(t) is the curve with the least area above phi_min plus --smooth x its summed squared third
difference (a QP over the 325 frames), zero outside the edited runs and outside [first - ramp, last + ramp] of each
stoop, monotone on those ramps (no velocity or acceleration jump). The edited runs are the frames where a first-pass
schedule is non-zero, widened by --pad frames inside the frames not in --keep (default: edits only in 0-112 and
198-324, so the stoop-2 ramp starts well before the original first exceeds the cap near frame 212), and carried to the
clip's first / last frame when they would stop short of it.
Dynamics (--dyn-iters Gauss-Newton passes): the built clip goes through contacts-, limits- and friction-loss-off inverse
dynamics with 21-frame Savitzky-Golay derivatives of the joint trajectory. Two quantities are kept feasible in every
edited frame: (a) the waist-pitch torque inside the PD envelope min(24, 40 (q + 0.314) + 5 qd) minus the 0.33 Nm
friction loss, backwards and forwards (minus --dyn-tol); (b) the ZMP from the floating-base wrench inside the sole
support hull by --zmp-margin, or no worse than the original minus 5 mm where the original is already worse. Both are
linearised in phi around the current pass (static slope by finite difference; the joint-space inertia rows along the
edit direction dq/dphi times the Savitzky-Golay second-derivative operator for the acceleration part) and added to the
schedule QP as soft linear constraints (trust region --dyn-trust per pass); the clip is then rebuilt.
Body poses / velocities are updated by the forward-kinematics difference and joint velocities by the converter-style
difference (as in scripts/limit_wbt_motion_joint_velocity.py), so untouched frames stay bit-identical.

Retargeting environment (mujoco, numpy, scipy, cvxpy), run from the repo root (deterministic, ~1 min with 16 workers):
  python build_largebox_reference.py IN.npz OUT.npz --cap 24 [--mjcf CONVERSION_MJCF] [--train-mjcf TRAINING_MJCF]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cvxpy as cp
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

CONV_MJCF = "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml"
TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM_IK = ("shoulder_pitch", "shoulder_roll", "elbow")  # re-solved; shoulder yaw and the wrist keep their angles
Y_AXIS = np.array([0.0, 1.0, 0.0])
HINGE_W = 30.0  # weight of the clearance hinges in the arm IK (m of hand error per m of violation)
# waist-pitch PD envelope of the FastSAC teacher (soft gains): tau = kp (target - q) - kd qd, target in [-0.64, 0.64],
# |tau| <= effort; the joint's friction loss (training MJCF) is taken off the envelope
# W48 COPY of validation/results/x2_largebox_reference_fix/build_largebox_reference.py (2026-12-10). The only change is
# this line: PD target bound 0.314 -> 0.64 rad and effort 24 -> 48 Nm (kp 40, kd 5 unchanged), i.e. the dynamic passes
# keep the SG21 waist-pitch demand inside min(48, 40 (q + 0.64) + 5 qd) - 0.33. The docstring above still describes
# the 24 Nm original. waist_pitch is still held at the soft band 0.9 x 0.314 = 0.2826 rad in the edited frames.
WP_KP, WP_KD, WP_TARGET, WP_EFFORT, WP_FRICTION = 40.0, 5.0, 0.64, 48.0, 0.33
SG_WIN, SG_ORDER = 21, 3

G = {}  # per-process state (models, clip, options, per-frame parameters); filled before each worker pool forks


# ----------------------------------------------------------------------------------------------------------------------
# model, geometry, measurements (the same definitions as the acceptance checks)
def load_train_model(path):
    """Training MJCF with contacts off (masses for the static torque, collision capsules for the clearances)."""
    spec = mujoco.MjSpec.from_file(path)
    for pair in list(spec.pairs):
        spec.delete(pair)
    for ex in list(spec.excludes):
        spec.delete(ex)
    model = spec.compile()
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return model


def lowest_z(m, d, g):
    p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    return p[2] - abs(R[2, 2]) * s[1] - s[0]


def horizontal(v):
    v = np.array([v[0], v[1], 0.0])
    return v / np.linalg.norm(v)


def rot(axis, angle):
    """Rotation matrix and quaternion for `angle` about `axis`."""
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, axis, angle)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3), q


def setup(src, train_mjcf, opts):
    m = load_train_model(train_mjcf)
    names = [str(n) for n in src["joint_names"]]
    assert [m.joint(i).name for i in range(1, m.njnt)] == names, "joint order of the training model and the clip differ"
    for b in ("pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link", "waist_pitch_link", "torso_link"):
        assert np.allclose(m.body(b).quat, [1, 0, 0, 0]), f"{b}: the closed-form trunk solve assumes an unrotated frame"
    assert np.allclose(m.body("left_hip_pitch_link").pos[[0, 2]], 0) and np.allclose(m.body("right_hip_pitch_link").pos[[0, 2]], 0)
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    bname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    G.update(m=m, d=mujoco.MjData(m), names=names, q0=src["joint_pos"], opts=opts)
    G["qi"] = {n: 7 + i for i, n in enumerate(names)}
    wp = m.joint("waist_pitch_joint").id
    G["wp_dof"] = m.jnt_dofadr[wp]
    G["wp_band"] = 0.9 * m.jnt_range[wp, 1] - 1e-9  # just inside the soft band 0.9 x 0.314 = 0.2826 rad
    G["wp0"] = G["q0"][:, G["qi"]["waist_pitch_joint"]].copy()
    T = len(G["q0"])
    # per-frame parameters of the edit (set by main before each worker pool is forked)
    G["c"] = np.ones(T)  # share of the waist_pitch change delta that turns the torso (the rest pitches the pelvis)
    G["wpt"] = np.minimum(G["wp0"], G["wp_band"])  # waist_pitch in an edited frame
    G["target"] = np.full(T, opts["cap"] - opts["load_margin"])  # static waist-pitch load target
    G["core"] = np.zeros(T, bool)
    G["leg_cols"] = {s: [G["qi"][f"{s}_{j}_joint"] for j in LEG] for s in SIDES}
    G["arm_cols"] = {s: [G["qi"][f"{s}_{j}_joint"] for j in ARM_IK] for s in SIDES}
    G["ankle"] = {s: m.body(f"{s}_ankle_roll_link").id for s in SIDES}
    G["arm_geoms"] = {s: [g for g in col if bname(g).startswith(s) and ("elbow" in bname(g) or "wrist" in bname(g))] for s in SIDES}
    G["hand_geom"] = {s: [g for g in col if bname(g) == f"{s}_wrist_roll_link"][0] for s in SIDES}  # = hand_tcp
    legs = [g for g in col if any(k in bname(g) for k in ("hip", "knee", "ankle"))]
    body = [g for g in col if bname(g) in ("pelvis", "torso_link")]
    G["obst"] = {s: [(g1, g2) for g1 in G["arm_geoms"][s] for g2 in legs + body + G["arm_geoms"][SIDES[1 - SIDES.index(s)]]]
                 for s in SIDES}
    G["legs_lr"] = [(g1, g2) for g1 in legs for g2 in legs if bname(g1).startswith("left") and bname(g2).startswith("right")]
    G["torso_legs"] = [(g1, g2) for g1 in col if bname(g1) == "torso_link" for g2 in legs]
    G["sole"] = [g for g in col if bname(g) in ("left_ankle_roll_link", "right_ankle_roll_link")]
    # per-frame references from the original clip
    ref = {k: [] for k in ("axis", "foot_pos", "foot_quat", "foot_out", "hand", "pelvis_R", "torso_R")}
    d = G["d"]
    for q in G["q0"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        ref["pelvis_R"].append(d.xmat[m.body("pelvis").id].reshape(3, 3).copy())
        ref["torso_R"].append(d.xmat[m.body("torso_link").id].reshape(3, 3).copy())
        # trunk lateral axis: horizontal and perpendicular to the spine (torso z); turning about it changes the lean only
        ref["axis"].append(horizontal(np.cross([0.0, 0.0, 1.0], ref["torso_R"][-1][:, 2])))
        ref["foot_pos"].append([d.xpos[G["ankle"][s]].copy() for s in SIDES])
        ref["foot_quat"].append([d.xquat[G["ankle"][s]].copy() for s in SIDES])
        ref["foot_out"].append([sign * horizontal(d.xmat[G["ankle"][s]].reshape(3, 3)[:, 1]) for s, sign in zip(SIDES, (1, -1))])
        ref["hand"].append([d.geom_xpos[G["hand_geom"][s]].copy() for s in SIDES])
    G["ref"] = {k: np.array(v) for k, v in ref.items()}
    # dynamics model for the perfect-tracking check: rigid body + armature + damping (contacts, limits, friction loss off)
    md = mujoco.MjModel.from_xml_path(train_mjcf)
    md.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
                            | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
    assert md.nv == m.nv and md.jnt_dofadr[md.joint("waist_pitch_joint").id] == G["wp_dof"]
    G["md"] = md


def measure(qpos, full=False):
    """Static waist-pitch torque, static CoM margin, left-right leg distance (+ hand height, clearances, lean)."""
    m, d = G["m"], G["d"]
    d.qpos[:] = qpos
    d.qvel[:] = 0
    d.qacc[:] = 0
    mujoco.mj_inverse(m, d)  # also runs the kinematics and the subtree CoMs
    out = {"load": abs(d.qfrc_inverse[G["wp_dof"]])}
    pts = []  # support: both end points of every sole capsule within 1 cm of the floor
    for g in G["sole"]:
        if lowest_z(m, d, g) < 0.01:
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
            pts += [(d.geom_xpos[g] + ax)[:2], (d.geom_xpos[g] - ax)[:2]]
    out["com_margin"] = np.nan
    if len(pts) >= 3:
        h = ConvexHull(np.array(pts))
        out["com_margin"] = float(np.min(-(h.equations[:, :2] @ d.subtree_com[1][:2] + h.equations[:, 2])))
    dist = lambda pairs: min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in pairs)  # noqa: E731
    out["self_leg"] = dist(G["legs_lr"])
    if full:
        out["hand_z"] = min(lowest_z(m, d, g) for s in SIDES for g in G["arm_geoms"][s])
        out["self_arm"] = min(dist(G["obst"][s]) for s in SIDES)
        out["self_trunk"] = dist(G["torso_legs"])
        out["lean"] = float(np.degrees(np.arccos(np.clip(d.xmat[m.body("torso_link").id][8], -1, 1))))
    return out


def waist_dynamics(q, dt):
    """Perfect-tracking demand: inverse dynamics (contacts, limits, friction loss off) with Savitzky-Golay (21 frames,
    cubic) tangent-space velocities / accelerations. Returns the backward and forward waist-pitch shortfall per frame
    (> 0: the demand exceeds what the PD envelope can give), the waist torque, and the ZMP (from the floating-base
    wrench) for the balance check."""
    md = G["md"]
    dd = mujoco.MjData(md)
    T = len(q)
    inc = np.zeros((T - 1, md.nv))
    for t in range(T - 1):
        mujoco.mj_differentiatePos(md, inc[t], 1.0, q[t], q[t + 1])
    u = np.concatenate([np.zeros((1, md.nv)), np.cumsum(inc, 0)], 0)
    qv = savgol_filter(u, SG_WIN, SG_ORDER, deriv=1, delta=dt, axis=0, mode="interp")
    qa = savgol_filter(u, SG_WIN, SG_ORDER, deriv=2, delta=dt, axis=0, mode="interp")
    tau, g6, Rp, pp = np.zeros(T), np.zeros((T, 6)), np.zeros((T, 3, 3)), np.zeros((T, 3))
    for t in range(T):
        dd.qpos[:] = q[t]
        dd.qvel[:] = qv[t]
        dd.qacc[:] = qa[t]
        mujoco.mj_inverse(md, dd)
        tau[t] = dd.qfrc_inverse[G["wp_dof"]]
        g6[t], Rp[t], pp[t] = dd.qfrc_inverse[:6], dd.xmat[1].reshape(3, 3), dd.xpos[1]
    wq, wv = q[:, G["qi"]["waist_pitch_joint"]], qv[:, G["wp_dof"]]
    back = np.minimum(WP_EFFORT, WP_KP * (wq + WP_TARGET) + WP_KD * wv) - WP_FRICTION
    fwd = np.minimum(WP_EFFORT, WP_KP * (WP_TARGET - wq) - WP_KD * wv) - WP_FRICTION
    zmp = np.array([zmp_of(g6[t], Rp[t], pp[t]) for t in range(T)])
    return -tau - back, tau - fwd, tau, zmp, (g6, Rp, pp)


def zmp_of(g6, R, p):
    """ZMP on the floor from the floating-base generalized force (linear part world frame, angular part body frame)."""
    F = g6[:3]
    Mo = R @ g6[3:6] + np.cross(p, F)
    return np.array([-Mo[1] / F[2], Mo[0] / F[2]])


def support_edges(q):
    """Unit outward normals n and offsets d (n.x + d <= 0 inside) of the support hull of the sole-capsule end points
    within 1 cm of the floor (as the acceptance check's CoM test)."""
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    pts = []
    for g in G["sole"]:
        if lowest_z(m, d, g) < 0.01:
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
            pts += [(d.geom_xpos[g] + ax)[:2], (d.geom_xpos[g] - ax)[:2]]
    if len(pts) < 3:
        return None
    return ConvexHull(np.array(pts)).equations


def zmp_margins(zmp, q):
    """Per frame: support hull equations and the ZMP margin (distance inside the hull, < 0 outside)."""
    eqs = [support_edges(qq) for qq in q]
    marg = np.array([np.nan if e is None else float(np.min(-(e[:, :2] @ z + e[:, 2]))) for e, z in zip(eqs, zmp)])
    return eqs, marg


# ----------------------------------------------------------------------------------------------------------------------
# the parametric pose
def trunk(t, theta, wpt, delta):
    """Pelvis back-pitch psi (about its own hip axis) and waist yaw / roll that turn the torso back by theta about the
    trunk lateral axis with waist_pitch = wpt. Closed form: the torso target in the pelvis frame is M; after the pelvis
    pitch it is Ry(psi) M = Rz(yaw) Ry(pitch) Rx(roll), whose pitch is -asin(A cos psi + B sin psi)."""
    ref = G["ref"]
    M = ref["pelvis_R"][t].T @ rot(ref["axis"][t], -theta)[0] @ ref["torso_R"][t]
    A, B = M[2, 0], -M[0, 0]
    r, phase = np.hypot(A, B), np.arctan2(B, A)
    assert r >= abs(np.sin(wpt)), f"frame {t}: no pelvis pitch gives waist_pitch {wpt}"
    roots = phase + np.array([1.0, -1.0]) * np.arccos(np.clip(-np.sin(wpt) / r, -1.0, 1.0))
    near = theta - delta  # the pelvis takes what the waist does not
    roots = (roots - near + np.pi) % (2 * np.pi) - np.pi + near
    psi = roots[np.argmin(np.abs(roots - near))]
    W = rot(Y_AXIS, psi)[0] @ M
    return psi, np.arctan2(W[1, 0], W[0, 0]), np.arctan2(W[2, 1], W[2, 2])


def leg_ik(q, side, tpos, tquat, iters=100):
    """Damped least squares on the 6 leg joints for the ankle_roll_link pose (root fixed); returns the residual."""
    m, d = G["m"], G["d"]
    cols = G["leg_cols"][side]
    dofs = [c - 1 for c in cols]
    jid = [m.joint(f"{side}_{j}_joint").id for j in LEG]
    lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
    body = G["ankle"][side]
    jp, jr, err = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros(6)
    neg, dq = np.zeros(4), np.zeros(4)
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err[:3] = tpos - d.xpos[body]
        mujoco.mju_negQuat(neg, d.xquat[body])
        mujoco.mju_mulQuat(dq, tquat, neg)
        mujoco.mju_quat2Vel(err[3:], dq, 1.0)
        if np.linalg.norm(err[:3]) < 1e-10 and np.linalg.norm(err[3:]) < 1e-9:
            break
        mujoco.mj_jacBody(m, d, jp, jr, body)
        J = np.vstack([jp[:, dofs], jr[:, dofs]])
        q[cols] = np.clip(q[cols] + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), err), lo, hi)
    return max(np.linalg.norm(err[:3]), 0.1 * np.linalg.norm(err[3:]))


def arm_ik(q, side, target, qref):
    """Shoulder pitch / roll + elbow: hand capsule centre close to `target`, --arm-reg pull to `qref`, hinge penalties
    for the floor and self clearances (scipy least squares within the joint limits)."""
    m, d, o = G["m"], G["d"], G["opts"]
    cols = G["arm_cols"][side]
    jid = [m.joint(f"{side}_{j}_joint").id for j in ARM_IK]
    lo, hi = m.jnt_range[jid, 0] + 1e-4, m.jnt_range[jid, 1] - 1e-4
    hg, geoms, pairs = G["hand_geom"][side], G["arm_geoms"][side], G["obst"][side]

    def residual(x):
        q[cols] = x
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        floor = [max(0.0, o["floor_ik"] - lowest_z(m, d, g)) for g in geoms]
        near = [max(0.0, o["self_ik"] - mujoco.mj_geomDistance(m, d, a, b, 0.1, None)) for a, b in pairs]
        return np.concatenate([d.geom_xpos[hg] - target, o["arm_reg"] * (x - qref), HINGE_W * np.array(floor + near)])

    if np.all(qref > lo) and np.all(qref < hi) and np.abs(residual(qref)).max() == 0.0:
        q[cols] = qref  # nothing to do: keep the joints bit-identical
        return
    sol = least_squares(residual, np.clip(qref, lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=300)
    q[cols] = sol.x


def pose(t, phi, e):
    """Edited configuration of frame t: waist_pitch at G["wpt"][t], torso turned back by phi + c * delta (rad), feet
    moved apart by e (m)."""
    q0, ref, o, qi = G["q0"][t], G["ref"], G["opts"], G["qi"]
    q = q0.copy()
    wpt = min(G["wpt"][t], G["wp0"][t])
    delta = G["wp0"][t] - wpt
    psi, yaw, roll = trunk(t, phi + G["c"][t] * delta, wpt, delta)
    q[[qi["waist_yaw_joint"], qi["waist_pitch_joint"], qi["waist_roll_joint"]]] = yaw, wpt, roll
    rq = np.zeros(4)
    mujoco.mju_mulQuat(rq, q0[3:7], rot(Y_AXIS, -psi)[1])  # pitch back about the pelvis's own hip axis
    q[3:7] = rq / np.linalg.norm(rq)
    for side in SIDES:  # the hip-pitch joints lie on that axis: everything below them stays in place
        q[qi[f"{side}_hip_pitch_joint"]] += psi
    G["leg_err"] = 0.0
    if e > 0:
        G["leg_err"] = max(leg_ik(q, side, ref["foot_pos"][t, i] + 0.5 * e * ref["foot_out"][t, i], ref["foot_quat"][t, i])
                           for i, side in enumerate(SIDES))
    w = 1.0 - np.exp(-(phi / o["phi_w"]) ** 2)  # hand target: arm joints unchanged (w=0) -> original world position (w=1)
    d = G["d"]
    d.qpos[:] = q
    mujoco.mj_kinematics(G["m"], d)
    rigid = [d.geom_xpos[G["hand_geom"][side]].copy() for side in SIDES]
    for i, side in enumerate(SIDES):
        arm_ik(q, side, (1.0 - w) * rigid[i] + w * ref["hand"][t, i], q0[G["arm_cols"][side]])
    return q


# ----------------------------------------------------------------------------------------------------------------------
# per-frame minima (run in a worker pool) and their smooth schedules
def bisect(ok, grid, iters, what):
    """Smallest x in [0, grid[-1]] with ok(x): first grid point that is ok, then bisection below it."""
    if ok(0.0):
        return 0.0
    lo = 0.0
    for x in grid:
        if ok(x):
            hi = x
            break
        lo = x
    else:
        raise RuntimeError(what)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def min_phi(t):
    """Smallest extra torso back-rotation with the static waist load under the frame's target and, in the frames being
    fixed, the static CoM at least --com-margin inside the support."""
    o = G["opts"]

    def ok(phi):
        r = measure(pose(t, phi, 0.0))
        return r["load"] <= G["target"][t] and (not G["core"][t] or r["com_margin"] >= o["com_target"])
    return bisect(ok, np.radians(np.arange(2.0, 91.0, 2.0)), 14, f"frame {t}: no trunk angle up to 90 deg meets the target")


def min_sep(args):
    """Smallest foot separation that gives --leg-clearance between the left and right leg capsules."""
    t, phi = args
    o = G["opts"]

    def ok(e):
        r = measure(pose(t, phi, e))
        return G["leg_err"] < 1e-6 and r["self_leg"] >= o["leg_target"]
    return bisect(ok, np.arange(0.001, 0.0101, 0.001), 12, f"frame {t}: no foot separation up to 10 mm gives the clearance")


def lin_frame(args):
    """Linearisation in phi at frame t of the backward waist-pitch demand -tau and of the floating-base generalized
    force: static slopes (gravity) and the joint-space inertia rows along the edit direction dq/dphi (these multiply
    the phi acceleration)."""
    t, phi, sep = args
    m, d, md = G["m"], G["d"], G["md"]
    eps = np.radians(0.5)
    qa, qb = pose(t, phi, sep), pose(t, phi + eps, sep)
    v = np.zeros(m.nv)
    mujoco.mj_differentiatePos(m, v, eps, qa, qb)
    stat = []
    for qq in (qa, qb):
        d.qpos[:] = qq
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        stat.append(np.concatenate([[-d.qfrc_inverse[G["wp_dof"]]], d.qfrc_inverse[:6]]))
    dd = mujoco.MjData(md)
    dd.qpos[:] = qa
    mujoco.mj_forward(md, dd)
    M = np.zeros((md.nv, md.nv))
    mujoco.mj_fullM(md, dd, M)
    return np.concatenate([(stat[1] - stat[0]) / eps, [-(M[G["wp_dof"]] @ v)], M[:6] @ v])


def build_frame(args):
    return pose(*args)


def check_frame(args):
    t, q, sep = args
    out = measure(q, full=True)  # leaves the kinematics of q in G["d"]
    d, ref = G["d"], G["ref"]
    out["foot_err"] = max(max(np.linalg.norm(d.xpos[G["ankle"][s]] - ref["foot_pos"][t, i] - 0.5 * sep * ref["foot_out"][t, i]),
                              0.2 * np.arccos(min(1.0, abs(np.dot(d.xquat[G["ankle"][s]], ref["foot_quat"][t, i])))))
                          for i, s in enumerate(SIDES))
    return out


def runs(mask):
    """[first, last] of every run of True frames."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def envelope(lo, allowed, lam, ramp, lin=None, cur=None, trust=None):
    """Smooth upper envelope of the per-frame minimum `lo`: x >= lo with the least area above lo plus `lam` times the
    summed squared third difference (both relative to max(lo)), zero outside [first - ramp, last + ramp] of every run
    of allowed frames that needs it, non-decreasing on the ramp in and non-increasing on the ramp out. Optional:
    soft linear constraints lin = (A, b), A x <= b + slack (slack in Nm, weighted heavily), and |x - cur| <= trust."""
    T = len(lo)
    if not np.any(lo > 0):
        return np.zeros(T)
    x = cp.Variable(T)
    cons = [x >= lo]
    zero = np.ones(T, bool)
    for a, b in runs(allowed):
        need = np.flatnonzero(lo[a:b + 1] > 0) + a
        if not len(need):
            continue
        f, l = need[0], need[-1]
        r0, r1 = max(a, f - ramp), min(b, l + ramp)
        zero[r0:r1 + 1] = False
        if r0 < f:
            cons.append(cp.diff(x[r0:f + 1]) >= 0)
        if l < r1:
            cons.append(cp.diff(x[l:r1 + 1]) <= 0)
    if zero.any():
        cons.append(x[np.flatnonzero(zero)] == 0)
    scale = lo.max()
    obj = cp.sum(x - lo) / scale + lam * cp.sum_squares(cp.diff(x, 3)) / scale**2
    if lin is not None:
        slack = cp.Variable(len(lin[1]), nonneg=True)
        cons.append(lin[0] @ x <= lin[1] + slack)
        obj = obj + 100.0 * cp.sum(slack)
    if trust is not None:
        cons.append(cp.abs(x - cur) <= trust)
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.CLARABEL)
    out = np.maximum(np.asarray(x.value), lo)
    out[out < 1e-7 * scale] = 0.0  # solver noise at the foot of the ramps
    return out


def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)  # C2: no velocity or acceleration jump at either end


def plateau(lo, inside, ramp):
    """max(lo), held from the first to the last frame that needs it, with C2 ramps of up to `ramp` frames that stay
    within the run of `inside` frames around them."""
    out = np.zeros(len(lo))
    need = np.flatnonzero(lo > 0)
    if not len(need):
        return out
    f, l = need[0], need[-1]
    assert inside[f:l + 1].all()
    a, b = f, l
    while a > 0 and inside[a - 1] and f - a < ramp:
        a -= 1
    while b < len(lo) - 1 and inside[b + 1] and b - l < ramp:
        b += 1
    t = np.arange(len(lo))
    up = smootherstep((t - a + 1) / (f - a + 1)) if f > a else (t >= f).astype(float)
    down = 1.0 - smootherstep((t - l) / (b - l + 1)) if b > l else (t <= l).astype(float)
    out[a:b + 1] = lo.max() * np.minimum(up, down)[a:b + 1]
    return out


def smooth_arms(q, q0, edited, sigma):
    """Gaussian smoothing (sigma frames) of the re-solved arm angles' offsets from the clip within every edited run
    (zero offset beyond a run's inner ends): removes the small kinks where an IK bound or clearance becomes active."""
    if sigma <= 0:
        return q
    m, T = G["m"], len(q)
    half = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    q = q.copy()
    for a, b in runs(edited):
        for side in SIDES:
            for c, j in zip(G["arm_cols"][side], ARM_IK):
                off = q[a:b + 1, c] - q0[a:b + 1, c]
                pad_l = np.full(half, off[0] if a == 0 else 0.0)
                pad_r = np.full(half, off[-1] if b == T - 1 else 0.0)
                off = np.convolve(np.concatenate([pad_l, off, pad_r]), k, mode="valid")
                lo, hi = m.jnt_range[m.joint(f"{side}_{j}_joint").id]
                q[a:b + 1, c] = np.clip(q0[a:b + 1, c] + off, lo, hi)
    return q


def edited_runs(support, allowed, pad):
    """The support runs widened by `pad` frames inside the allowed frames, carried to the clip's first / last frame
    when they would stop short of it."""
    T = len(support)
    out = np.zeros(T, bool)
    for a, b in runs(support):
        a0, b0 = a, b
        while a0 > 0 and allowed[a0 - 1] and a - a0 < pad:
            a0 -= 1
        while b0 < T - 1 and allowed[b0 + 1] and b0 - b < pad:
            b0 += 1
        if allowed[:a0].all():
            a0 = 0
        if allowed[b0 + 1:].all():
            b0 = T - 1
        out[a0:b0 + 1] = True
    return out


def boundary_profile(edited, n, T, offset=0):
    """For every frame of an edited run: smootherstep((k + offset) / n) of its distance k from a run end next to an
    untouched frame (not a clip end), i.e. a C2 rise to 1 over the n frames into the run; 1 elsewhere."""
    prof = np.ones(T)
    for a, b in runs(edited):
        k = np.arange(a, b + 1)
        if a > 0:
            prof[a:b + 1] = np.minimum(prof[a:b + 1], smootherstep((k - a + offset) / n))
        if b < T - 1:
            prof[a:b + 1] = np.minimum(prof[a:b + 1], smootherstep((b - k + offset) / n))
    return prof


def share_profile(edited, n, T, s_end, s_start):
    """Torso share c of the waist_pitch change: s_end at the last edited frame before kept frames, s_start at the first
    edited frame after kept frames, C2 rise to 1 over n frames into the run; 1 elsewhere."""
    c = np.ones(T)
    for a, b in runs(edited):
        k = np.arange(a, b + 1)
        if a > 0:
            c[a:b + 1] = np.minimum(c[a:b + 1], s_start + (1.0 - s_start) * smootherstep((k - a) / n))
        if b < T - 1:
            c[a:b + 1] = np.minimum(c[a:b + 1], s_end + (1.0 - s_end) * smootherstep((b - k) / n))
    return c


# ----------------------------------------------------------------------------------------------------------------------
# clip I/O (same conventions as convert_data_format_mj.py / limit_wbt_motion_joint_velocity.py)
def quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_to_rotvec(q):
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-12, v / np.maximum(s, 1e-12) * ang, 2 * v)


def converter_qvel(qpos, dt):
    """Root and joint velocities exactly as convert_data_format_mj.py computes them (central differences, and its
    world-frame root angular velocity from q[t+1] * conj(q[t-1]), copied to the end frames)."""
    lin = np.gradient(qpos[:, :3], dt, axis=0)
    rq = qpos[:, 3:7]
    omega = quat_to_rotvec(quat_mul(rq[2:], rq[:-2] * np.array([1, -1, -1, -1]))) / (2 * dt)
    omega = np.concatenate([omega[:1], omega, omega[-1:]], 0)
    dof = np.gradient(qpos[:, 7:], dt, axis=0)
    return np.concatenate([lin, omega, dof], 1)


def ang_acc(quat_wxyz, dt):
    """Frame-to-frame world angular acceleration magnitude of a body (2nd difference of its orientation), index t is
    centred on frame t + 1."""
    r = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
    w = (r[1:] * r[:-1].inv()).as_rotvec() / dt
    return np.linalg.norm(np.diff(w, axis=0), axis=1) / dt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("motion")
    ap.add_argument("out")
    ap.add_argument("--cap", type=float, required=True, help="max static waist-pitch gravity torque (Nm)")
    ap.add_argument("--repo", default=".", help="repo root (for scripts/ and the default model paths)")
    ap.add_argument("--mjcf", default=None, help=f"conversion MJCF (default REPO/{CONV_MJCF})")
    ap.add_argument("--train-mjcf", default=None, help=f"training MJCF (default REPO/{TRAIN_MJCF})")
    ap.add_argument("--load-margin", type=float, default=1.2, help="per-frame static target is cap minus this (Nm)")
    ap.add_argument("--com-margin", type=float, default=0.025, help="static CoM inside the support hull (m)")
    ap.add_argument("--leg-clearance", type=float, default=0.004, help="left-right leg capsule distance (m)")
    ap.add_argument("--floor-clearance", type=float, default=0.045, help="arm capsules above the floor (m)")
    ap.add_argument("--self-clearance", type=float, default=0.010, help="arm capsules from legs/pelvis/torso/arm (m)")
    ap.add_argument("--arm-reg", type=float, default=0.3, help="arm IK weight on the joint change (m per rad)")
    ap.add_argument("--phi-w", type=float, default=6.0, help="hand-target blend scale (deg)")
    ap.add_argument("--arm-smooth", type=float, default=1.5, help="Gaussian sigma for the arm offsets (frames)")
    ap.add_argument("--smooth", type=float, default=3e4, help="jerk weight of the trunk schedule")
    ap.add_argument("--ramp", type=int, default=12, help="longest ramp in / out of a schedule (frames)")
    ap.add_argument("--pad", type=int, default=12, help="edited frames added beyond the schedule at a kept-frame side")
    ap.add_argument("--keep", type=int, nargs=2, default=[113, 197],
                    help="first / last frame that must not be edited (the acceptance spec protects 115-195: editing "
                         "frame 114 or 196 would change the converter velocities of 115 / 195; 113 puts the forced "
                         "waist_pitch step at 112|113, where the clip's own hip pitch has jerk headroom)")
    ap.add_argument("--step-share", type=float, nargs="+", default=[0.3, 0.5],
                    help="share of the forced one-frame waist_pitch step at a kept-frame boundary taken by the torso "
                         "(the rest by the pelvis); one value for both boundaries, or two: at the end of a run "
                         "before kept frames (112|113) and at the start of a run after kept frames (197|198); "
                         "negative: in proportion to the clip's own peak angular accelerations of torso_link and pelvis")
    ap.add_argument("--step-blend", type=int, default=10, help="frames over which the torso share blends in (C2)")
    ap.add_argument("--wp-release", type=int, default=0,
                    help="instead of the step: ramp waist_pitch back to the clip value over this many frames at a "
                         "kept-frame boundary (breaks the 0.2826 rad band in those frames)")
    ap.add_argument("--dyn-iters", type=int, default=4, help="passes of the dynamic (SG21 inverse dynamics) refinement")
    ap.add_argument("--dyn-edges", type=int, default=1,
                    help="also constrain the first / last 10 frames of the clip (one-sided Savitzky-Golay fit there)")
    ap.add_argument("--zmp-margin", type=float, default=0.01,
                    help="dynamic ZMP kept this far inside the support, or no worse than the original - 5 mm (m)")
    ap.add_argument("--dyn-tol", type=float, default=0.2, help="dynamic demand kept this far inside the envelope (Nm)")
    ap.add_argument("--dyn-ramp", type=int, default=30, help="longest schedule ramp in the dynamic passes (frames)")
    ap.add_argument("--dyn-trust", type=float, default=8.0, help="largest schedule change per dynamic pass (deg)")
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    ap.add_argument("--schedule-out", default=None, help="optional .npz with the per-frame schedules")
    a = ap.parse_args(argv)

    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "scripts"))
    from limit_wbt_motion_joint_velocity import BODY_KEYS, forward_kinematics  # noqa: E402

    t_start = time.time()
    with np.load(a.motion, allow_pickle=False) as f:
        src = {k: np.array(f[k]) for k in f.files}
    q0 = src["joint_pos"]
    T = len(q0)
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])
    opts = dict(cap=a.cap, load_margin=a.load_margin, com_target=a.com_margin, leg_target=a.leg_clearance,
                floor_ik=a.floor_clearance, self_ik=a.self_clearance, arm_reg=a.arm_reg, phi_w=np.radians(a.phi_w))
    setup(src, str(a.train_mjcf or repo / TRAIN_MJCF), opts)
    names, qi = G["names"], G["qi"]
    allowed = np.ones(T, bool)
    allowed[a.keep[0]:a.keep[1] + 1] = False

    base = [measure(q0[t], full=True) for t in range(T)]
    L0 = np.array([b["load"] for b in base])
    SL0 = np.array([b["self_leg"] for b in base])
    G["core"] = core = (L0 > a.cap) & allowed  # the frames the edit is meant to fix
    print(f"[largebox] {a.motion}: {T} frames, cap {a.cap} Nm (static target cap - {a.load_margin}); original static "
          f"waist load max {L0.max():.1f} Nm, {int((L0 > a.cap).sum())} frames over the cap")

    def pool():
        return mp.get_context("fork").Pool(a.workers)  # forked after G is updated: workers see the current parameters

    def schedule(region, frames):
        """phi_min on `frames`, then its smooth envelope inside `region`."""
        phi_min = np.zeros(T)
        with pool() as p:
            phi_min[frames] = p.map(min_phi, frames)
        return phi_min, envelope(phi_min, region, a.smooth, a.ramp)

    def build(phi, edited):
        """Foot separation (where the clip's own legs nearly touch), poses, arm smoothing, per-frame checks."""
        frames = np.flatnonzero(edited)
        e_min = np.zeros(T)
        todo = [t for t in frames if SL0[t] < a.leg_clearance + 0.003]
        with pool() as p:
            e_min[todo] = p.map(min_sep, [(t, phi[t]) for t in todo])
            sep = plateau(e_min, edited, a.ramp)
            q = q0.copy()
            q[frames] = p.map(build_frame, [(t, phi[t], sep[t]) for t in frames])
            q = smooth_arms(q, q0, edited, a.arm_smooth)
            after = list(base)
            for t, r in zip(frames, p.map(check_frame, [(t, q[t], sep[t]) for t in frames])):
                after[t] = r
        return q, sep, e_min, after

    # 1. first pass (torso share 1 everywhere): where the schedule is needed -> the edited runs
    todo = [t for t in range(T) if allowed[t] and (L0[t] > G["target"][t] - 2.0 or core[t])]
    phi_min, phi = schedule(allowed, todo)
    edited = edited_runs(phi > 0, allowed, a.pad)
    # 2. the forced waist_pitch step next to the kept frames: torso share blends to --step-share there (or, with
    #    --wp-release, waist_pitch ramps back to the clip value); then the schedule again, inside the edited runs
    if a.wp_release > 0:
        # waist_pitch: the band inside the run, back to the clip value towards the first untouched frame
        rel = boundary_profile(edited, a.wp_release + 1, T, offset=1)
        G["wpt"] = G["wp0"] - (G["wp0"] - np.minimum(G["wp0"], G["wp_band"])) * rel
    else:
        shares = list(a.step_share) * (2 if len(a.step_share) == 1 else 1)
        for i, sh in enumerate(shares):
            if sh < 0:
                bn = [str(n) for n in src["body_names"]]
                peak = {b: ang_acc(src["body_quat_w"][:, bn.index(b)], dt).max() for b in ("torso_link", "pelvis")}
                shares[i] = peak["torso_link"] / (peak["torso_link"] + peak["pelvis"])
        print(f"  waist_pitch step share (torso / pelvis): run end {shares[0]:.2f} / {1 - shares[0]:.2f}, run start "
              f"{shares[1]:.2f} / {1 - shares[1]:.2f}")
        G["c"] = share_profile(edited, a.step_blend, T, shares[0], shares[1])
    frames = np.flatnonzero(edited)
    phi_min, phi = schedule(edited, list(frames))
    q, sep, e_min, after = build(phi, edited)

    # 3. dynamics: keep the perfect-tracking waist-pitch demand (SG21 inverse dynamics) inside the PD envelope and the
    #    ZMP inside the support (no worse than min(--zmp-margin, original - 5 mm)), by the schedule QP with both
    #    linearised around the previous pass, then rebuild (Gauss-Newton style)
    centred = np.zeros(T, bool)
    centred[SG_WIN // 2:T - SG_WIN // 2] = True  # the Savitzky-Golay fit is centred there
    S2 = np.stack([savgol_filter(np.eye(T)[s], SG_WIN, SG_ORDER, deriv=2, delta=dt, mode="interp") for s in range(T)], 1)
    back0, fwd0, _, zmp0, _ = waist_dynamics(q0, dt)
    zm0 = zmp_margins(zmp0, q0)[1]
    zfloor = np.minimum(a.zmp_margin, np.nan_to_num(zm0, nan=a.zmp_margin) - 0.005)
    rows = np.flatnonzero(edited & (centred | bool(a.dyn_edges)))
    for it in range(a.dyn_iters + 1):
        back, fwd, _, zmp, (g6, Rp, pp) = waist_dynamics(q, dt)
        eqs, zm = zmp_margins(zmp, q)
        zshort = np.nan_to_num(zfloor - zm, nan=0.0)
        worst = max(back[rows].max(), fwd[rows].max())
        print(f"  dynamics pass {it}: waist demand over the PD envelope in {int((back[rows] > 0).sum())} edited frames "
              f"(max {max(back[rows].max(), 0):.1f} Nm), forward {int((fwd[rows] > 0).sum())}; ZMP short of its floor in "
              f"{int((zshort[rows] > 0).sum())} (max {max(zshort[rows].max(), 0) * 100:.1f} cm)")
        if (worst <= 0 and zshort[rows].max() <= 1e-4) or it == a.dyn_iters:
            break
        lin = np.zeros((T, 14))
        with pool() as p:
            lin[frames] = np.array(p.map(lin_frame, [(t, phi[t], sep[t]) for t in frames]))
        J = np.diag(lin[:, 0]) + lin[:, 7][:, None] * S2  # d(backward demand)/d(phi): static slope + inertia x SG2
        Jr = J[rows]
        A = [Jr, -Jr]
        b = [-a.dyn_tol - back[rows] + Jr @ phi, -a.dyn_tol - fwd[rows] - Jr @ phi]
        for t in rows:  # ZMP rows where it is within 3 cm of its floor
            if eqs[t] is None or zm[t] > zfloor[t] + 0.03:
                continue
            h = 1e-3 * np.abs(g6[t]).max()
            Jz = np.stack([(zmp_of(g6[t] + h * e, Rp[t], pp[t]) - zmp_of(g6[t] - h * e, Rp[t], pp[t])) / (2 * h)
                           for e in np.eye(6)], 1)  # dZMP / d(base wrench), 2 x 6
            Z = np.outer(Jz @ lin[t, 1:7], np.eye(T)[t]) + np.outer(Jz @ lin[t, 8:14], S2[t])  # dZMP / dphi, 2 x T
            n, off = eqs[t][:, :2], eqs[t][:, 2]
            marg = -(n @ zmp[t] + off)  # per edge; margin' = marg - n.Z (x - phi) >= floor
            A.append(n @ Z)
            b.append(marg - zfloor[t] + n @ Z @ phi)
        phi = envelope(phi_min, edited, a.smooth, a.dyn_ramp, lin=(np.vstack(A), np.concatenate(b)), cur=phi,
                       trust=np.radians(a.dyn_trust))
        q, sep, e_min, after = build(phi, edited)
    zmp_rep = (zm0, zm)

    # ---- body states (FK difference) and velocities (converter difference) ----
    mc = mujoco.MjModel.from_xml_path(str(a.mjcf or repo / CONV_MJCF))
    assert [mc.joint(i).name for i in range(1, mc.njnt)] == names, "joint order of the conversion model and the clip differ"
    qvel = src["joint_vel"] + (converter_qvel(q, dt) - converter_qvel(q0, dt))  # untouched frames: + 0.0 exactly
    old = forward_kinematics(mc, q0, src["joint_vel"])
    new = forward_kinematics(mc, q, qvel)
    for k in ("body_pos_w", "body_quat_w"):
        assert np.abs(old[k] - src[k]).max() < 1e-9, f"{k}: the conversion model does not reproduce the clip"
    out = dict(src)
    out["joint_pos"], out["joint_vel"] = q, qvel
    for k in BODY_KEYS:
        out[k] = src[k] + (new[k] - old[k])
    # frames whose converter stencil (t-1, t, t+1; the end frames copy their neighbour's root rate) sees no edit
    hit = np.zeros(T + 2, bool)
    hit[frames + 1] = True
    touched = hit[:-2] | hit[1:-1] | hit[2:]
    touched[0] |= touched[1]
    touched[-1] |= touched[-2]
    for k in ("joint_pos", "joint_vel", *BODY_KEYS):
        bad = np.flatnonzero(np.any((out[k] != src[k]).reshape(T, -1), axis=1) & ~touched)
        assert not len(bad), f"{k} changed outside the edit, frames {bad}"
    np.savez(a.out, **out)
    if a.schedule_out:
        np.savez(a.schedule_out, phi_min=phi_min, phi=phi, sep_min=e_min, sep=sep, c=G["c"], wpt=G["wpt"],
                 target=G["target"], load0=L0, dyn_back=back, dyn_back0=back0, zmp_margin=zmp_rep[1],
                 zmp_margin0=zmp_rep[0])

    # ---- summary and self-check ----
    get = lambda lst, k: np.array([x[k] for x in lst])  # noqa: E731
    wp = qi["waist_pitch_joint"]
    print(f"[largebox] edited frames: {', '.join(f'{r0}-{r1}' for r0, r1 in runs(edited))} ({len(frames)} of {T}); "
          f"waist_pitch {q0[frames, wp].max():.4f} -> {q[frames, wp].max():.4f} rad")
    for name, (s0, s1) in {"stoop 1": (0, a.keep[0]), "stoop 2": (a.keep[1] + 1, T)}.items():
        sl = slice(s0, s1)
        theta = phi + G["c"] * (G["wp0"] - G["wpt"]) * edited
        print(f"  {name}: torso turned back by up to {np.degrees(theta[sl].max()):.1f} deg; torso lean max "
              f"{get(base, 'lean')[sl].max():.1f} -> {get(after, 'lean')[sl].max():.1f} deg; static waist load max "
              f"{L0[sl].max():.1f} -> {get(after, 'load')[sl].max():.1f} Nm; lowest arm capsule "
              f"{get(base, 'hand_z')[sl].min() * 100:.1f} -> {get(after, 'hand_z')[sl].min() * 100:.1f} cm; feet moved apart "
              f"by up to {sep[sl].max() * 1000:.1f} mm ({sep[sl].max() * 500:.1f} mm each)")
    dq = np.degrees(np.abs(q[:, 7:] - q0[:, 7:])).max(0)
    print("  largest joint changes (deg): " + ", ".join(f"{names[j]} {dq[j]:.1f}" for j in np.argsort(-dq)[:8]))
    segs = {"stoop1 0-104": (0, 105), "carry 105-209": (105, 210), "s2 onset 210-239": (210, 240),
            "stoop2 210-324": (210, 325)}
    print("  SG21 waist-pitch demand over the PD envelope, frames / max Nm (orig -> edit): " + "; ".join(
        f"{k} {int((back0[s0:s1] > 0).sum())}/{max(back0[s0:s1].max(), 0):.1f} -> {int((back[s0:s1] > 0).sum())}/"
        f"{max(back[s0:s1].max(), 0):.1f}" for k, (s0, s1) in segs.items())
        + f"; forward demand over the envelope in edited frames {int((fwd[edited] > 0).sum())} (max {max(fwd[edited].max(), 0):.1f} Nm)")
    print("  SG21 ZMP margin vs the sole support, min cm / frames < 0 (orig -> edit): " + "; ".join(
        f"{k} {np.nanmin(zmp_rep[0][s0:s1]) * 100:.1f}/{int((zmp_rep[0][s0:s1] < 0).sum())} -> "
        f"{np.nanmin(zmp_rep[1][s0:s1]) * 100:.1f}/{int((zmp_rep[1][s0:s1] < 0).sum())}"
        for k, (s0, s1) in {"stoop1 0-104": (0, 105), "carry 105-209": (105, 210), "stoop2 210-324": (210, 325)}.items()))
    bn = [str(n) for n in src["body_names"]]
    acc = {b: (ang_acc(src["body_quat_w"][:, bn.index(b)], dt), ang_acc(out["body_quat_w"][:, bn.index(b)], dt))
           for b in ("pelvis", "torso_link")}
    for r0, r1 in runs(edited):
        for e in ([r1] if r1 < T - 1 else []) + ([r0 - 1] if r0 > 0 else []):  # boundary between frames e and e+1
            w = slice(max(e - 5, 0), min(e + 4, T - 2))
            print(f"  boundary {e}|{e + 1}: phi {np.degrees(phi[e if e == r1 else e + 1]):.2f} deg, ang. acc. max (orig -> "
                  f"edit) " + ", ".join(f"{b} {acc[b][0][w].max():.1f} -> {acc[b][1][w].max():.1f} rad/s2" for b in acc)
                  + f" (clip max {acc['pelvis'][0].max():.1f} / {acc['torso_link'][0].max():.1f})")
            # waist_pitch second difference at the kept frame next to the boundary: built value and the lower bound
            # that any edit with waist_pitch <= 0.2826 in the edited frame must reach (kept frames fixed)
            k, n1, n2 = (e + 1, e + 2, e) if e == r1 else (e, e - 1, e + 1)  # kept frame, its kept and edited neighbour
            band = 0.9 * 0.314
            lb = max(0.0, -(q0[n1, wp] - 2 * q0[k, wp] + band)) / dt**2
            built = abs(q[n1, wp] - 2 * q[k, wp] + q[n2, wp]) / dt**2
            print(f"    waist_pitch {q[n2, wp]:.4f} | {q[k, wp]:.4f}: second difference at frame {k} {built:.1f} rad/s2"
                  + (f", forced minimum {lb:.1f}" if a.wp_release == 0 else "")
                  + f" (clip max {np.abs(np.diff(q0[:, wp], 2)).max() / dt**2:.1f})")
    checks = {
        "static waist load <= cap": get(after, "load").max() <= a.cap,
        "CoM >= 2 cm inside in the fixed frames": np.nanmin(get(after, "com_margin")[core]) >= 0.02,
        "arm capsules >= 3 cm above the floor": get(after, "hand_z").min() >= 0.03,
        "arm / leg-leg clearance >= 3 mm (edited)": min(get(after, "self_arm")[frames].min(), get(after, "self_leg")[frames].min()) >= 0.003,
        "feet held (IK residual < 1 um)": max(after[t]["foot_err"] for t in frames) < 1e-6,
    }
    if a.wp_release == 0:  # with --wp-release the release frames are above the band by design
        checks["waist_pitch <= 0.2826 (edited)"] = q[frames, wp].max() <= 0.9 * 0.314 + 1e-9
    print(f"  CoM margin in the fixed frames min {np.nanmin(get(after, 'com_margin')[core]) * 100:.1f} cm; edited frames min "
          f"distance arm {get(after, 'self_arm')[frames].min() * 1000:.1f} mm, leg-leg {get(after, 'self_leg')[frames].min() * 1000:.1f} mm, "
          f"torso-leg {get(after, 'self_trunk')[frames].min() * 1000:.1f} mm")
    print("  self-check: " + "; ".join(f"{k} {'OK' if v else 'FAIL'}" for k, v in checks.items()))
    print(f"[largebox] wrote {a.out} ({time.time() - t_start:.0f} s)")
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
