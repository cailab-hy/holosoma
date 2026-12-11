#!/usr/bin/env python3
"""Lower-body fix of the X2 largebox reference (sub3_largebox_003): flat, pinned stance feet and the static CoM back
inside the support in the stoops, hands off the floor.

Problem (X2 retarget, training MJCF, contacts off). The stance feet rock in pitch (rms ~1 deg, e.g. -5..+6 deg) and dig
into the floor (deepest -21 mm, 165 frames below -5 mm); in the deep stoops the heels are 2-3 cm up and the static CoM
is 1.7-4.2 cm in FRONT of the support (ahead of the toes), so a perfect tracker tips forward; the lowest arm geom is
1 mm into the floor in 49 frames.

Edit (the torso keeps its world orientation in every frame; the waist pitch is never changed):
  Root    The retarget's single-frame root jitter (up to 18 m/s2) is capped at --root-acc per axis by the smallest
          change (least squares, <= 4.4 mm): in the clip the feet jitter with it, a pinned foot would pass it to the knee;
          the feet outside stance get the same correction (the cap moves the whole body). The pelvis's single-frame
          angular wobble (up to 88 rad/s2 at f175; G1 reference p99 / max 59 / 72) is capped at --pelvis-acc by the
          smallest turn of the pelvis made through the waist yaw / roll joints, so the torso's world orientation is
          exactly kept and the static waist-pitch load can only go down (8 frames, <= 0.3 deg).
  Stance  per foot: lowest sole point < --contact (1.5 cm) and slow sole centre (Savitzky-Golay 9-frame 3-D speed
          < --v-slow), short contact gaps merged, the heel-off before a step / heel strike after one (heel rising /
          falling faster than --heel-rate) cut off, short runs dropped -> stance phases. In a stance phase the foot
          is flat (sole plane horizontal, lowest point exactly at z = 0) and pinned: sole-centre xy and yaw = their
          medians over the phase. Where a joint limit (hip / ankle roll) keeps the flat sole out of reach in some
          frame of a phase, the pin is turned (<= --pin-yaw) and / or moved along the foot's lateral axis
          (<= --pin-lat) by the smallest grid offset that makes it reachable (else the least tilt); what is left is
          reported. Outside the phases the foot returns to the clip over --ramp frames (C2 smootherstep weight, never
          past half the gap to the foot's next phase): sole centre = clip + the pin offset of the phase's end frame,
          scaled; orientation: ramp out = the end frame's turn, scaled, on top of the clip's own heel rise; ramp in =
          slerp from the clip's orientation to the flat pin. Swing and the source motion's large slides (carry
          shuffle landings, stoop-1 rise pivot; shared with the G1 reference) are kept. Wherever the sole would still
          be below the floor (slides, ramps) the foot is lifted by the smallest smooth z offset (QP: least area + jerk
          penalty, zero in stance). Where a swing foot comes closer than --leg-clearance to the other leg (the clip's
          carry steps already touch, -5 mm), it is pushed away along the stance foot's lateral axis (smooth profile).
  CoM     In the stoops (frames outside --keep-carry) the root (pelvis) translates back along a fixed horizontal
          direction per stoop (the mean inward normal of the support edge that the CoM is beyond) by s(t), so that the
          static CoM is >= --com-margin (4 cm: about a fifth of the ~19.5 cm sole behind the toe line, so that a ~2 deg
          forward tracking sag does not tip the robot onto its toes) inside the support (hull of the sole-capsule end
          points within 1 cm of the floor, as the acceptance checks use) in the holds (runs of >= --hold-min frames with
          both feet in stance) and >= --com-margin-step (2 cm) in the other stoop frames with a stance foot and both feet
          down (steps: one foot in its heel-off / landing ramp, the 1-cm support is narrow there): per-frame bisection
          with the legs and hands re-solved gives the per-frame minimum smin(t). The upper body translates rigidly with
          the root (torso world orientation and lean unchanged).
  Dynamics  s(t) is then re-solved with the ZMP of a perfect tracker (inverse dynamics of the whole clip, contacts off,
          21-frame Savitzky-Golay derivatives of the central-difference velocities: the physics verification's
          measure), since the shift's own acceleration moves the ZMP by about (z_c / g) x the CoM acceleration (~5 cm
          per m/s2): Gauss-Newton passes of a QP over s (s >= smin, s >= 0, frame-to-frame acceleration <=
          --shift-acc, zero outside --shift-zone; least area + squared acceleration + squared jerk, i.e. plateaus through
          the holds) with the ZMP linearised per frame around the current clip (d ZMP / d s from the root moved along u
          with the legs re-solved, d ZMP / d s'' from the same joint-space direction as an acceleration, times the
          SG21 acceleration operator), required inside every edge of the 1-cm support by >= --zmp-margin in the stoop
          double-support frames (both feet within 1 cm, frames <= / >= --zmp-stoops) and elsewhere by >= min(
          --zmp-margin, the clip's - --zmp-worse) (or, where the fixed feet alone already give less, no more than 2 mm
          below the no-shift clip); in single-stance frames (the other foot in swing, ramp weight < 0.5, possibly
          hovering within 1 cm) also against the stance foot alone, no worse than without the shift (2 mm); soft, with
          a heavily weighted slack. The stoop-1 shift unwinds during the rise and must be zero early in the carry's
          first stance (left 110-136 is at its joint limits with the clip's root); the clip's first and last frames
          are free (no ramp to zero is forced at the clip's end).
  Root z  Lift: where moving the pelvis back flexes the hips so far that the torso comes closer to a thigh than
          max(--trunk-min, min(--trunk-keep, the clip's own distance)) on the training capsules (IsaacSim imports the
          URDF with its cylinders made capsules: the MJCF shapes), the root is lifted by the smallest smooth amount
          (stoop 1, <= 8 mm). Drop: where a leg cannot reach its foot target with the knee >= --knee-ok (13 deg; the
          clip's min is 15.1) within the joint limits (the right foot held flat at the end of stance 142-171 while the
          clip already lifts the heel, hip roll at its 13.5-deg stop), the root goes down by the smallest smooth amount
          (carry, <= 7 mm). Both: per-frame bisection, smooth envelope (QP, acceleration <= --z-acc).
  Legs    6-D leg IK per frame (root fixed at its new position; knee kept >= --knee-min off the straight-leg
          singularity) onto the foot targets: damped least squares; where a joint limit makes the exact pose
          infeasible, bounded least squares keeps position (stance: sole-centre xy and lowest point at z = 0; else the
          pivot = soft-min of the target's sole end points), yaw and no floor penetration, and gets the sole as close
          to the target pitch / roll as the limits allow.
  Arms    shoulder pitch / roll and elbow: smallest change (least squares from the clip's angles) that lifts the lowest
          elbow/wrist/hand geom to --hand-aim (smooth lift schedule; >= --hand-clearance after smoothing), keeps the
          arm >= --self-clearance from legs, pelvis, torso and the other arm, and does not raise the static waist-pitch
          load (each moved arm's share of it goes down by >= --load-aim: the arms swing back towards the hips instead of
          forward); offsets Gaussian-smoothed (--arm-smooth), frames the smoothing pushed back under a limit (floor,
          clearance or the clip's load) re-projected.
  Clean-up  where the edit pushed a joint's frame-to-frame acceleration over the clip's own maximum for that joint,
          the joint is smoothed in a small window (QP) in frames where it may move (leg joints outside their foot's
          stance), kept only if no floor / hand / clearance / CoM / waist-load / knee / ZMP check breaks; an arm window
          that breaks one is redone with that arm's shoulder pitch / roll and elbow together and the forearm clearance,
          arm floor and waist load linearised as constraints.
Velocities and body arrays use the converter conventions: joint_vel = orig + conv_qvel(new) - conv_qvel(old); body
arrays = orig + FK(new) - FK(old) (conversion MJCF); frames whose converter stencil sees no change are bit-identical.

usage (retargeting python, repo root; deterministic, ~10 min with 16 workers):
  python -B fix_feet_com.py IN.npz OUT.npz [--schedule-out SCHED.npz]
  python -B fix_feet_com.py IN.npz OUT.npz --no-shift --trunk-min -1 --trunk-keep -1   (feet / knee / arms only: the
      input for build_largebox_reference.py, whose trunk lean-back makes its own CoM / ZMP)
Exit code 0 when every self-check passes (printed at the end), 2 otherwise.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cvxpy as cp
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

FIX_DIR = "validation/results/x2_largebox_reference_fix"
CONV_MJCF = "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml"
TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
URDF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf"
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM_IK = ("shoulder_pitch", "shoulder_roll", "elbow")
SUPPORT_Z = 0.01  # sole end points within this height count as support (as build / check_largebox_reference)

G = {}  # per-process state, filled before each worker pool forks


# ----------------------------------------------------------------------------------------------------------------------
# model and geometry
def load_train_model(path):
    spec = mujoco.MjSpec.from_file(path)
    for pair in list(spec.pairs):
        spec.delete(pair)
    for ex in list(spec.excludes):
        spec.delete(ex)
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


def lowest_z(m, d, g):
    p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    return p[2] - abs(R[2, 2]) * s[1] - s[0]


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def setup(src, train_mjcf, opts):
    m = load_train_model(train_mjcf)
    names = [str(n) for n in src["joint_names"]]
    assert [m.joint(i).name for i in range(1, m.njnt)] == names, "joint order of the training model and the clip differ"
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    bname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    G.update(m=m, d=mujoco.MjData(m), names=names, q0=src["joint_pos"].copy(), opts=opts)
    qi = {n: 7 + i for i, n in enumerate(names)}
    G["qi"] = qi
    G["leg_cols"] = {s: [qi[f"{s}_{j}_joint"] for j in LEG] for s in SIDES}
    G["leg_rng"] = {s: np.array([m.jnt_range[m.joint(f"{s}_{j}_joint").id] for j in LEG]) for s in SIDES}
    for s in SIDES:  # IK keeps the knee off the straight-leg singularity (the clip bends it >= 15 deg everywhere)
        k = LEG.index("knee")
        G["leg_rng"][s][k, 0] = max(G["leg_rng"][s][k, 0], np.radians(opts.get("knee_min", 10.0)))
    G["arm_cols"] = {s: [qi[f"{s}_{j}_joint"] for j in ARM_IK] for s in SIDES}
    G["arm_rng"] = {s: np.array([m.jnt_range[m.joint(f"{s}_{j}_joint").id] for j in ARM_IK]) for s in SIDES}
    G["ankle"] = {s: m.body(f"{s}_ankle_roll_link").id for s in SIDES}
    # sole: the 7 capsules of each foot, their end points (ankle_roll_link frame) and radii
    G["sole"] = {s: [g for g in col if bname(g) == f"{s}_ankle_roll_link"] for s in SIDES}
    ends, rad = {}, {}
    for s in SIDES:
        e, r = [], []
        for g in G["sole"][s]:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE and m.geom_bodyid[g] == G["ankle"][s]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            ax = R.reshape(3, 3)[:, 2] * m.geom_size[g][1]
            e += [m.geom_pos[g] + ax, m.geom_pos[g] - ax]
            r += [m.geom_size[g][0]] * 2
        ends[s], rad[s] = np.array(e), np.array(r)
        assert np.ptp(ends[s][:, 2]) < 1e-9 and np.ptp(rad[s]) < 1e-12, "sole capsules are assumed coplanar"
    G["ends"], G["rad"] = ends, rad
    e = ends["left"]
    # sole centre: middle of the sole length, on the sole plane (bottom of the capsules)
    G["cl"] = np.array([0.5 * (e[:, 0].min() + e[:, 0].max()), 0.0, e[0, 2] - rad["left"][0]])
    G["heel_pts"] = e[:, 0] < e[:, 0].min() + 0.03  # rear end points (for the heel height)
    G["arm_geoms"] = {s: [g for g in col if bname(g).startswith(s) and ("elbow" in bname(g) or "wrist" in bname(g))]
                      for s in SIDES}
    legs = [g for g in col if any(k in bname(g) for k in ("hip", "knee", "ankle"))]
    trunk = [g for g in col if bname(g) == "torso_link"]
    pelvis = [g for g in col if bname(g) == "pelvis"]
    G["obst"] = {s: [(g1, g2) for g1 in G["arm_geoms"][s] for g2 in legs + trunk + pelvis + G["arm_geoms"][SIDES[1 - i]]]
                 for i, s in enumerate(SIDES)}
    side = lambda g: "l" if bname(g).startswith("left") else ("r" if bname(g).startswith("right") else "c")  # noqa: E731
    G["pairs_leg"] = [(g1, g2) for g1 in legs for g2 in legs if side(g1) == "l" and side(g2) == "r"]
    G["pairs_arm_leg"] = [(g1, g2) for s in SIDES for g1 in G["arm_geoms"][s] for g2 in legs]
    G["pairs_arm"] = [p for s in SIDES for p in G["obst"][s]]
    G["pairs_trunk"] = [(g1, g2) for g1 in trunk for g2 in legs]
    G["q0_arm"] = None
    G["wp_dof"] = m.jnt_dofadr[m.joint("waist_pitch_joint").id]
    G["rne"] = np.zeros(m.nv)
    G["pelvis"] = m.body("pelvis").id


def kin(q):
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return d


def foot_state(d, s):
    """Ankle pose, sole end-point bottoms (world z), sole centre, yaw."""
    R = d.xmat[G["ankle"][s]].reshape(3, 3).copy()
    p = d.xpos[G["ankle"][s]].copy()
    w = p + G["ends"][s] @ R.T
    return dict(R=R, p=p, pts=w, bottom=w[:, 2] - G["rad"][s], c=p + R @ G["cl"], yaw=np.arctan2(R[1, 0], R[0, 0]))


def tilt_deg(R):
    """Sole pitch (+: heel up / toe down) and roll (+: left edge up), degrees."""
    return np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))), np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1)))


def support_hull_pts(d, z=SUPPORT_Z):
    pts = []
    for s in SIDES:
        f = foot_state(d, s)
        pts += list(f["pts"][f["bottom"] < z, :2])
    return np.array(pts)


def hull_margin(pts, xy):
    """Signed distance of xy inside the convex hull of pts (negative outside; distance to the polygon when outside)."""
    if len(pts) < 3:
        return np.nan
    try:
        h = ConvexHull(pts)
    except Exception:
        return np.nan
    v = h.equations[:, :2] @ xy + h.equations[:, 2]
    if (v <= 0).all():
        return float(-v.max())
    hp = pts[h.vertices]
    best = np.inf
    for i in range(len(hp)):
        a, b = hp[i], hp[(i + 1) % len(hp)]
        t = np.clip(np.dot(xy - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(xy - (a + t * (b - a))))
    return float(-best)


def com_xy(q):
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return d.subtree_com[1][:2].copy()


def com_margin(q):
    c = com_xy(q)  # leaves the kinematics of q in G["d"]
    return hull_margin(support_hull_pts(G["d"]), c), c


# ----------------------------------------------------------------------------------------------------------------------
# dynamics: ZMP of a perfect tracker (inverse dynamics of the whole clip, contacts off, 21-frame Savitzky-Golay
# derivatives of the central-difference joint velocities, as the physics verification computes it)
SG_WIN, SG_ORDER = 21, 3


def zmp_at(q, v, acc):
    """ZMP on the floor from the floating-base generalized force (linear part world frame, angular part pelvis frame)."""
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    d.qvel[:] = v
    d.qacc[:] = acc
    mujoco.mj_inverse(m, d)
    f = d.qfrc_inverse[0:3]
    M = d.xmat[G["pelvis"]].reshape(3, 3) @ d.qfrc_inverse[3:6]
    xr = d.xpos[G["pelvis"]]
    return np.array([xr[0] - (M[1] + xr[2] * f[0]) / f[2], xr[1] + (M[0] - xr[2] * f[1]) / f[2]])


def tangent_vel(Q, dt):
    m = G["m"]
    T = len(Q)
    qv = np.zeros((T, m.nv))
    for t in range(T):
        a_, b_ = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qv[t], (b_ - a_) * dt, Q[a_], Q[b_])
    return qv


def zmp_traj(Q, dt):
    """Per frame: ZMP (SG21 full inverse dynamics), smoothed velocities and accelerations."""
    qv = tangent_vel(Q, dt)
    V = savgol_filter(qv, SG_WIN, SG_ORDER, axis=0, mode="interp")
    A = savgol_filter(qv, SG_WIN, SG_ORDER, deriv=1, delta=dt, axis=0, mode="interp")
    return np.array([zmp_at(Q[t], V[t], A[t]) for t in range(len(Q))]), V, A


def sg_acc_operator(T, dt):
    """T x T matrix of the (linear) map trajectory -> SG21 acceleration used by zmp_traj (central differences, one-sided
    at the clip's ends, then the Savitzky-Golay first derivative with mode interp)."""
    D = np.zeros((T, T))
    for t in range(T):
        a_, b_ = max(t - 1, 0), min(t + 1, T - 1)
        D[t, b_] += 1.0 / ((b_ - a_) * dt)
        D[t, a_] -= 1.0 / ((b_ - a_) * dt)
    return savgol_filter(D, SG_WIN, SG_ORDER, deriv=1, delta=dt, axis=0, mode="interp")


def support_info(q):
    """1-cm support of frame q: hull points, hull equations (n.x + c <= 0 inside; None without a hull), and whether
    both feet are down (lowest sole point < 1 cm)."""
    d = kin(q)
    pts = support_hull_pts(d)
    both = all(foot_state(d, s)["bottom"].min() < SUPPORT_Z for s in SIDES)
    eq = None
    if len(pts) >= 3:
        try:
            eq = ConvexHull(pts).equations
        except Exception:
            eq = None
    return pts, eq, both


def zmp_jac(t):
    """Frame t: d ZMP / d s (static part: root moved along u(t), legs re-solved, same velocities and accelerations) and
    d ZMP / d s'' (the same joint-space direction as an acceleration), around the current clip G["Qk"]."""
    u = G["u"][t]
    if not np.any(u):
        return np.zeros(2), np.zeros(2)
    m = G["m"]
    q, v, acc = G["Qk"][t], G["Vk"][t], G["Ak"][t]
    h = 1e-3
    qa_, _ = pose(t, offset(t))
    qb_, _ = pose(t, offset(t) + h * u)
    J = np.zeros(m.nv)
    J[0:3] = u
    qp = q.copy()
    qp[:3] += h * u
    for s in SIDES:
        for c in G["leg_cols"][s]:
            J[c - 1] = (qb_[c] - qa_[c]) / h
            qp[c] += qb_[c] - qa_[c]
    z0 = zmp_at(q, v, acc)
    return (zmp_at(qp, v, acc) - z0) / h, (zmp_at(q, v, acc + 0.01 * J) - z0) / 0.01


# ----------------------------------------------------------------------------------------------------------------------
# leg IK
def leg_ik_exact(q, s, tpos, tR, iters=100):
    """Damped least squares on the 6 leg joints for the ankle_roll_link pose (root fixed), clamped to the limits.
    Returns the residual (position m, orientation rad / 10)."""
    m, d = G["m"], G["d"]
    cols = G["leg_cols"][s]
    dofs = [c - 1 for c in cols]
    lo, hi = G["leg_rng"][s][:, 0], G["leg_rng"][s][:, 1]
    body = G["ankle"][s]
    jp, jr, err = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros(6)
    tq, neg, dq = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(tq, tR.reshape(-1))
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err[:3] = tpos - d.xpos[body]
        mujoco.mju_negQuat(neg, d.xquat[body])
        mujoco.mju_mulQuat(dq, tq, neg)
        mujoco.mju_quat2Vel(err[3:], dq, 1.0)
        if np.linalg.norm(err[:3]) < 1e-11 and np.linalg.norm(err[3:]) < 1e-10:
            break
        mujoco.mj_jacBody(m, d, jp, jr, body)
        J = np.vstack([jp[:, dofs], jr[:, dofs]])
        step = J.T @ np.linalg.solve(J @ J.T + 1e-9 * np.eye(6), err)
        n = np.abs(step).max()
        if n > 0.1:
            step *= 0.1 / n  # at most ~6 deg per joint per iteration: stays on the clip's IK branch
        q[cols] = np.clip(q[cols] + step, lo, hi)
    return max(np.linalg.norm(err[:3]), 0.1 * np.linalg.norm(err[3:]))


def leg_ik_soft(q, s, tpos, tR, stance, x0):
    """Bounded least squares when the exact pose is outside the joint limits. Kept (hard): yaw and, in stance, the
    sole-centre xy and the lowest sole point at z = 0; outside stance, the target's lowest sole end point (the pivot,
    e.g. the toe in a heel-off; a soft-min of the end points, so it moves continuously to the sole middle as the target
    flattens) and no sole point below the floor. The sole pitch / roll get as close to the target as the limits allow
    (soft)."""
    m, d = G["m"], G["d"]
    cols = G["leg_cols"][s]
    lo, hi = G["leg_rng"][s][:, 0], G["leg_rng"][s][:, 1]
    ws = G["opts"]["soft_w"]
    ctgt = tpos + tR @ G["cl"]
    ends = G["ends"][s]
    zt = (tpos + ends @ tR.T)[:, 2]
    wt = np.exp(-(zt - zt.min()) / 0.002)
    piv = (wt / wt.sum()) @ ends  # soft-min of the sole end points: toe / heel when tilted, sole middle when flat
    ptgt = tpos + tR @ piv

    def res(x):
        q[cols] = x
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        f = foot_state(d, s)
        rv = Rot.from_matrix(tR.T @ f["R"]).as_rotvec()  # target-local: x roll, y pitch, z yaw
        if stance:
            pos = np.r_[f["c"][:2] - ctgt[:2], f["bottom"].min()]
            pen = 0.0
        else:
            pos = f["p"] + f["R"] @ piv - ptgt
            pen = 30.0 * max(0.0, -f["bottom"].min())  # no other sole point below the floor (stiff)
        return np.r_[30.0 * pos, 30.0 * rv[2], ws * 0.1 * rv[0], ws * 0.1 * rv[1], 30.0 * pen]

    sol = least_squares(res, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=600)
    q[cols] = sol.x
    r = res(sol.x)
    G["soft_cost"] = float(sol.cost)
    return max(np.abs(r[:3]).max(), np.abs(r[3])) / 30.0


def solve_legs(q, t, targets):
    """Both legs of frame t onto targets[s] = (pos, R, stance). Returns per side the residual of the exact solve and
    whether the soft solve was used."""
    out = {}
    for s in SIDES:
        tpos, tR, stance = targets[s]
        x0 = q[G["leg_cols"][s]].copy()
        r = leg_ik_exact(q, s, tpos, tR, iters=200)
        soft = False
        if r > 1e-7:  # limit-bound: three starts (the clamped DLS result, the frame's own start, the clip's legs),
            #           the one that keeps the hard part (residual <= 1e-6) with the least soft cost (sole tilt)
            cols = G["leg_cols"][s]
            best = None
            for init in (q[cols].copy(), x0, G["q0_ref"][t, cols].copy()):
                q[cols] = init
                rr = leg_ik_soft(q, s, tpos, tR, stance, init)
                key = (rr > 1e-6, G["soft_cost"] if rr <= 1e-6 else rr)
                if best is None or key < best[0]:
                    best = (key, rr, q[cols].copy())
            r = best[1]
            q[cols] = best[2]
            soft = True
        out[s] = (r, soft)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# per-frame pose (root offset + feet + legs + arms) and its measures; run in worker pools
def frame_targets(t, push=None):
    T = G["foot_T"]
    out = {}
    for s in SIDES:
        p = T[s]["p"][t] + np.array([0.0, 0.0, G["lift"][s][t]]) + G["push"][s][t]
        if push is not None and push[0] == s:
            p = p + push[1]
        out[s] = (p, T[s]["R"][t], bool(T[s]["stance"][t]))
    return out


def offset(t, up=None, dz=None):
    """Root offset of frame t from the (jitter-capped) clip root: backward shift s u, plus the vertical schedules (up:
    torso-thigh clearance in the stoops; dz: drop where a stance leg is out of reach). up / dz override the current."""
    up = G["up"][t] if up is None else up
    dz = G["dz"][t] if dz is None else dz
    return G["s"][t] * G["u"][t] + np.array([0.0, 0.0, up - dz])


def wp_torque(q):
    """Signed static waist-pitch torque (gravity only; = mj_inverse with zero velocity and acceleration)."""
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_comVel(m, d)  # cvel / cdof_dot of zero velocity (mj_rne reads them; mj_inverse elsewhere sets them)
    mujoco.mj_rne(m, d, 0, G["rne"])
    return float(G["rne"][G["wp_dof"]])


def trunk_dist(q):
    """Torso vs leg collision capsules (training MJCF; IsaacSim imports the URDF with its cylinders made capsules)."""
    m, d = G["m"], kin(q)
    return min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in G["pairs_trunk"])


def knee_deg(q, s):
    return float(np.degrees(q[G["leg_cols"][s][LEG.index("knee")]]))


def pose(t, off, push=None):
    """Frame t: root moved by off (3) from the clip, legs on the foot targets, everything else from G["qbase"]."""
    q = G["qbase"][t].copy()
    q[:3] = G["root0"][t] + off
    info = solve_legs(q, t, frame_targets(t, push))
    return q, info


def build_frame(t):
    return pose(t, offset(t))


def bisect(ok, grid, iters):
    """Smallest x in [0, grid[-1]] with ok(x) (first grid point that is ok, then bisection below it); nan if none."""
    if ok(0.0):
        return 0.0
    lo, hi = 0.0, None
    for x in grid:
        if ok(x):
            hi = x
            break
        lo = x
    if hi is None:
        return np.nan
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def min_shift(t):
    """Smallest backward root shift along u(t) with the static CoM >= com_margin + com_tol inside the support."""
    o = G["opts"]
    tgt = G["mreq"][t] + o["com_tol"]
    zoff = offset(t) - G["s"][t] * G["u"][t]
    return bisect(lambda x: com_margin(pose(t, x * G["u"][t] + zoff)[0])[0] >= tgt,
                  np.arange(0.01, o["max_shift"] + 1e-9, 0.01), 16)


def min_drop(t):
    """Smallest root drop (current backward shift and lift kept) that lets every leg whose knee is below knee_ok reach
    its foot target exactly (all joint limits) with the knee >= knee_ok; else knee >= knee_ok alone; nan if neither."""
    o = G["opts"]
    q, _ = pose(t, offset(t, dz=0.0))
    short = [s for s in SIDES if knee_deg(q, s) < o["knee_ok"] - 1e-9]
    if not short:
        return 0.0
    grid = np.arange(0.001, 0.0301, 0.001)

    def ok(dz, exact):
        q, info = pose(t, offset(t, dz=dz))
        return all(knee_deg(q, s) >= o["knee_ok"] - 1e-9 and not (exact and info[s][1]) for s in short)

    v = bisect(lambda x: ok(x, True), grid, 12)
    return bisect(lambda x: ok(x, False), grid, 12) if np.isnan(v) else v


def min_up(t):
    """Smallest root lift (current backward shift kept) that gives the torso / thigh capsules trunk_req(t)."""
    return bisect(lambda h: trunk_dist(pose(t, offset(t, up=h))[0]) >= G["trunk_req"][t] + G["opts"]["trunk_tol"],
                  np.arange(0.001, 0.0401, 0.001), 12)


def leg_dist(q):
    m, d = G["m"], kin(q)
    return min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in G["pairs_leg"])


def min_push(args):
    """Smallest push of the moving (swing) foot along n that gives leg_target between the legs."""
    t, s, n = args
    return bisect(lambda e: leg_dist(pose(t, offset(t), (s, e * n))[0]) >= G["opts"]["leg_target"],
                  np.arange(0.002, 0.0401, 0.002), 14)


def tilt_total(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


def pin_pose(s, k, dyaw=0.0, dlat=0.0):
    """Ankle position and orientation of phase k's pinned flat foot, optionally turned by dyaw and moved by dlat along
    the foot's lateral axis."""
    cxy, yk = G["pins"][s][k]
    Rk = rz(yk + dyaw)
    ck = np.r_[cxy + dlat * Rk[:2, 1], 0.0]
    return ck - Rk @ G["cl"], Rk


def phase_eval(args):
    """Largest and mean sole tilt (deg) over the stance frames of phase k with the pin changed by (dyaw, dlat), the
    current root schedule and the leg IK (exact, else limit-bound)."""
    s, k, dyaw, dlat = args
    p0, p1 = G["phase_runs"][s][k]
    tpos, tR = pin_pose(s, k, dyaw, dlat)
    cols = G["leg_cols"][s]
    tilts, knees = [], []
    for t in range(p0, p1 + 1):
        q = G["qbase"][t].copy()
        q[:3] = G["root0"][t] + offset(t)
        x0 = q[cols].copy()
        if leg_ik_exact(q, s, tpos, tR, iters=200) > 1e-7:
            leg_ik_soft(q, s, tpos, tR, True, q[cols].copy())
            if tilt_total(foot_state(kin(q), s)["R"]) > 5.0:
                q[cols] = x0
                leg_ik_soft(q, s, tpos, tR, True, x0)
        tilts.append(tilt_total(foot_state(kin(q), s)["R"]))
        knees.append(np.degrees(q[cols[LEG.index("knee")]]))
    return max(tilts), float(np.mean(tilts)), min(knees)


def arm_frame(t):
    """Smallest shoulder pitch / roll / elbow change (from the clip's angles) that puts the lowest arm geom of each arm
    >= the frame's floor target, keeps the arm >= self_ik from legs, pelvis, torso and the other arm, and does not raise
    the static waist-pitch load: each arm's own share of the waist-pitch gravity torque (the torque is a sum over the
    bodies above the waist, so the two arms add independently) may only move towards zero from the clip's (by
    load_aim when the arm has to move)."""
    m, d, o = G["m"], G["d"], G["opts"]
    q = G["qlegs"][t].copy()
    for s in SIDES:
        q[G["arm_cols"][s]] = G["q0"][t, G["arm_cols"][s]]
    sgn = np.sign(G["tau0"][t])
    for s in SIDES:
        cols = G["arm_cols"][s]
        lo, hi = G["arm_rng"][s][:, 0] + 1e-6, G["arm_rng"][s][:, 1] - 1e-6
        floor_t = G["arm_floor"][s][t]
        geoms, pairs = G["arm_geoms"][s], G["obst"][s]
        x0 = q[cols].copy()
        q[cols] = G["q0_ref"][t, cols]
        tau_ref = wp_torque(q)  # this arm at the clip's angles, the other as it is now

        def viol(x, aim):
            q[cols] = x
            ld = max(0.0, sgn * (wp_torque(q) - tau_ref) + aim)  # leaves the kinematics of q in d
            fl = [max(0.0, floor_t - lowest_z(m, d, g)) for g in geoms]
            nr = [max(0.0, o["self_ik"] - mujoco.mj_geomDistance(m, d, a, b, 0.1, None)) for a, b in pairs]
            return np.array(fl + nr), ld

        v0, l0 = viol(x0, 0.0)
        if v0.max() == 0.0 and l0 == 0.0:
            q[cols] = x0
            continue

        def res(x):
            v, ld = viol(x, o["load_aim"])
            return np.concatenate([o["arm_reg"] * (x - x0), 1000.0 * v, [o["load_w"] * ld]])

        sol = least_squares(res, np.clip(x0, lo, hi), bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=600)
        q[cols] = sol.x
    return q[[c for s in SIDES for c in G["arm_cols"][s]]]


def arm_violation(q, floor, self_min, t=None):
    """Largest shortfall of the arm geoms below `floor` or of the arm self-clearance below `self_min`; with t, also the
    static waist-pitch load above the clip's (Nm, counted as metres x 1e-2)."""
    v = 0.0
    if t is not None:
        v = max(v, 1e-2 * (abs(wp_torque(q)) - abs(G["tau0"][t])))
    m, d = G["m"], kin(q)
    for s in SIDES:
        for g in G["arm_geoms"][s]:
            v = max(v, floor - lowest_z(m, d, g))
        for a_, b_ in G["obst"][s]:
            v = max(v, self_min - mujoco.mj_geomDistance(m, d, a_, b_, 0.1, None))
    return v


def arm_heights(q):
    """Lowest arm geom per arm with the clip's arm angles (root / legs / waist of q)."""
    q = q.copy()
    for s in SIDES:
        q[G["arm_cols"][s]] = G["q0_arm"][s]
    d = kin(q)
    return [min(lowest_z(G["m"], d, g) for g in G["arm_geoms"][s]) for s in SIDES]


def measure_frame(q):
    """Per-frame quantities for the checks."""
    m, d = G["m"], G["d"]
    d.qpos[:] = q
    d.qvel[:] = 0
    d.qacc[:] = 0
    mujoco.mj_inverse(m, d)
    out = {"load": abs(d.qfrc_inverse[m.jnt_dofadr[m.joint("waist_pitch_joint").id]])}
    out["lean"] = float(np.degrees(np.arccos(np.clip(d.xmat[m.body("torso_link").id][8], -1, 1))))
    com = d.subtree_com[1][:2].copy()
    out["com"] = com
    for s in SIDES:
        f = foot_state(d, s)
        out[f"{s}_low"] = f["bottom"].min()
        out[f"{s}_heel"] = f["bottom"][G["heel_pts"]].min()
        out[f"{s}_tilt"] = tilt_deg(f["R"])
        out[f"{s}_c"] = f["c"]
        out[f"{s}_yaw"] = f["yaw"]
    out["margin"] = hull_margin(support_hull_pts(d), com)
    allp = np.concatenate([foot_state(d, s)["pts"][:, :2] for s in SIDES])
    out["margin_flat"] = hull_margin(allp, com)
    out["margin_strict5"] = hull_margin(support_hull_pts(d, 0.005), com)
    out["hand_z"] = min(lowest_z(m, d, g) for s in SIDES for g in G["arm_geoms"][s])
    dist = lambda pairs: min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in pairs)  # noqa: E731
    out["self_arm"] = dist(G["pairs_arm"])
    out["self_arm_leg"] = dist(G["pairs_arm_leg"])
    out["self_leg"] = dist(G["pairs_leg"])
    out["self_trunk"] = dist(G["pairs_trunk"])
    for s in SIDES:
        out[f"{s}_knee"] = knee_deg(q, s)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# schedules
def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask).astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def solve_qp(prob):
    """Clarabel; on a numerical failure OSQP (high accuracy)."""
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000, polish=True)
    return prob


def smooth_upper(need, zero, lam):
    """x >= need, x = 0 on `zero`, least area plus lam x summed squared third difference (both relative to max(need))."""
    T = len(need)
    if not np.any(need > 0):
        return np.zeros(T)
    scale = need.max()
    x = cp.Variable(T)
    cons = [x >= need, x >= 0]
    if zero.any():
        cons.append(x[np.flatnonzero(zero)] == 0)
    obj = cp.sum(x - need) / scale + lam * cp.sum_squares(cp.diff(x, 3)) / scale**2
    solve_qp(cp.Problem(cp.Minimize(obj), cons))
    out = np.maximum(np.asarray(x.value), need)
    out[zero] = 0.0
    out[out < 1e-7 * scale] = 0.0
    return out


def envelope(lo, allowed, lam, ramp, acc=None):
    """Smooth upper envelope of the per-frame minimum lo (as build_largebox_reference.envelope): x >= lo with the least
    area plus lam x summed squared third difference, zero outside [first - ramp, last + ramp] of every allowed run that
    needs it, non-decreasing on the ramp in and non-increasing on the ramp out."""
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
    if acc is not None:  # frame-to-frame acceleration bound (keeps the dynamic ZMP shift of the schedule small)
        xx = cp.hstack([0.0, x, x[-1]])  # zero before the clip, held after it
        cons.append(cp.abs(cp.diff(xx, 2)) <= acc)
    scale = lo.max()
    obj = cp.sum(x - lo) / scale + lam * cp.sum_squares(cp.diff(x, 3)) / scale**2
    prob = solve_qp(cp.Problem(cp.Minimize(obj), cons))
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"schedule QP: {prob.status}")
    out = np.maximum(np.asarray(x.value), lo)
    out[zero] = 0.0
    out[out < 1e-7 * scale] = 0.0
    return out


def zmp_schedule(sk, smin, zone, lin, zreq, A, dt, o):
    """Backward root shift s(t) with the dynamics: s >= smin (static CoM), s = 0 outside `zone`, s >= 0, frame-to-frame
    acceleration <= shift_acc, |s - sk| <= trust; per frame t of `lin` (= (t, n, c, Zk, Pz, Az): support-hull edges and
    the ZMP of the current clip with its slopes) the linearised ZMP
        zmp(t) = Zk + Pz (s - sk)(t) + Az (A (s - sk))(t)          (A: the SG21 acceleration operator)
    is at least zreq(t) (or the entry's own requirement, a 7th field) inside every edge (soft: a heavily weighted
    slack per frame). Objective: least area plus the
    summed squared acceleration and jerk (plateaus through the holds, slow unwinds) plus the slack."""
    import scipy.sparse as sps
    T = len(sk)
    rows, cols, vals, const, req, sl = [], [], [], [], [], []
    k = 0
    frames = sorted({x[0] for x in lin})
    fidx = {t: i for i, t in enumerate(frames)}
    for entry in lin:
        t, n, c, Zk, Pz, Az = entry[:6]
        rq = entry[6] if len(entry) > 6 else zreq[t]
        nz = np.flatnonzero(np.abs(A[t]) > 1e-12)
        for ne, ce in zip(n, c):
            p, q = float(ne @ Pz), float(ne @ Az)
            marg = -(float(ne @ Zk) + ce)  # current margin to this edge
            r = np.zeros(T)
            r[t] -= p
            r[nz] -= q * A[t, nz]
            js = np.flatnonzero(r)
            rows += [k] * len(js)
            cols += list(js)
            vals += list(r[js])
            const.append(marg - float(r @ sk))
            req.append(rq)
            sl.append(fidx[t])
            k += 1
    R = sps.csr_matrix((vals, (rows, cols)), shape=(k, T))
    S = sps.csr_matrix((np.ones(k), (np.arange(k), sl)), shape=(k, len(frames)))
    x = cp.Variable(T)
    slack = cp.Variable(len(frames), nonneg=True)
    cons = [x >= np.maximum(smin, 0.0), R @ x + np.array(const) + S @ slack >= np.array(req),
            cp.abs(cp.diff(x, 2)) <= o["shift_acc"] * dt**2, cp.abs(x - sk) <= o["zmp_trust"]]
    if (~zone).any():
        cons.append(x[np.flatnonzero(~zone)] == 0)
    obj = (o["shift_area"] * cp.sum(x) / 0.01 + o["shift_accw"] * cp.sum_squares(cp.diff(x, 2)) / dt**4
           + o["shift_jerkw"] * cp.sum_squares(cp.diff(x, 3)) / dt**6 + 1e3 * cp.sum(slack) / 0.001)
    prob = solve_qp(cp.Problem(cp.Minimize(obj), cons))
    if prob.status not in ("optimal", "optimal_inaccurate"):  # the trust region against the acceleration bound
        prob = solve_qp(cp.Problem(cp.Minimize(obj), cons[:3] + cons[4:]))
    if prob.status not in ("optimal", "optimal_inaccurate"):
        np.savez("zmp_qp_infeasible.npz", sk=sk, smin=smin, zone=zone)
        raise RuntimeError(f"ZMP schedule QP: {prob.status} (smin and the zone saved to zmp_qp_infeasible.npz)")
    out = np.asarray(x.value).copy()
    out[~zone] = 0.0
    out = np.maximum(out, np.maximum(smin, 0.0))
    out[np.abs(out) < 1e-7] = 0.0
    sv = np.zeros(T)
    sv[frames] = np.asarray(slack.value)
    return out, sv


def cap_root_acc(r, acc_max, dt):
    """Smallest change of the root trajectory (per axis, least squares) that keeps its frame-to-frame acceleration
    within acc_max: removes the retarget's single-frame root jitter, which a pinned foot would otherwise pass on to
    the leg joints (in the clip the feet jitter with it). Axes already within the cap are returned unchanged."""
    out = r.copy()
    for i in range(r.shape[1]):
        if np.abs(np.diff(r[:, i], 2)).max() <= acc_max * dt**2:
            continue
        x = cp.Variable(len(r))
        cons = [cp.abs(cp.diff(r[:, i] + x, 2)) <= acc_max * dt**2]
        cp.Problem(cp.Minimize(cp.sum_squares(x)), cons).solve(solver=cp.CLARABEL)
        dx = np.asarray(x.value)
        dx[np.abs(dx) < 1e-9] = 0.0
        out[:, i] = r[:, i] + dx
    return out


def cap_pelvis_wobble(q, acc_max, dt, iters=6):
    """Smallest change of the pelvis orientation that keeps its frame-to-frame angular acceleration (norm) within
    acc_max (the retarget's single-frame pelvis wobble, which the pinned stance legs would otherwise absorb), with the
    torso's world orientation kept exactly: the change is made by the waist yaw / roll joints (the waist pitch sits on
    its stop through the carry), the pelvis turning the other way; the static waist-pitch load may only go down (the
    waist-pitch axis turns with the yaw / roll joints). Least total change (sum of per-frame norms, so it stays on the
    frames that need it). Returns the new qpos (root quaternion and waist yaw / roll) and the per-frame pelvis turn
    (rad)."""
    m, d = G["m"], G["d"]
    T = len(q)
    out = q.copy()
    wc = [G["qi"]["waist_yaw_joint"], G["qi"]["waist_roll_joint"]]
    wj = [m.joint("waist_yaw_joint").id, m.joint("waist_roll_joint").id]
    tb, pb = m.body("torso_link").id, m.body("pelvis").id
    Rt = np.array([kin(q[t]).xmat[tb].reshape(3, 3).copy() for t in range(T)])  # torso world orientation (kept)
    lim = acc_max * dt**2

    def apply(t, row, y):
        row = row.copy()
        row[wc] += y
        qq = row.copy()
        qq[3:7] = [1.0, 0.0, 0.0, 0.0]
        dd = kin(qq)
        Rrel = dd.xmat[pb].reshape(3, 3).T @ dd.xmat[tb].reshape(3, 3)  # pelvis -> torso with the new waist
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, (Rt[t] @ Rrel.T).reshape(-1))
        row[3:7] = qt * np.sign(np.dot(qt, q[t, 3:7]))
        return row

    for _ in range(iters):
        R = Rot.from_quat(out[:, [4, 5, 6, 3]])
        w = np.array([(R[t + 1] * R[t].inv()).as_rotvec() for t in range(T - 1)])
        a = np.diff(w, axis=0)
        if np.linalg.norm(a, axis=1).max() <= lim * (1 + 1e-6):
            break
        B, gl = np.zeros((T, 3, 2)), np.zeros((T, 2))
        for t in range(T):
            B[t] = np.stack([kin(out[t]).xaxis[j] for j in wj], 1)  # world axes of the waist yaw / roll joints
            l0 = abs(wp_torque(out[t]))
            gl[t] = [(abs(wp_torque(apply(t, out[t], 1e-6 * e))) - l0) / 1e-6 for e in np.eye(2)]
        y = cp.Variable((T, 2))
        dlt = cp.vstack([-B[t] @ y[t] for t in range(T)])  # pelvis turn when the waist turns by y, torso held
        a2 = a + dlt[2:] - 2 * dlt[1:-1] + dlt[:-2]
        cons = [cp.norm(a2, 2, axis=1) <= lim * (1 - 1e-3),
                cp.sum(cp.multiply(gl, y), axis=1) + cp.multiply(0.05 * np.linalg.norm(gl, axis=1), cp.norm(y, 2, axis=1)) <= 0]
        obj = cp.sum(cp.norm(y, 2, axis=1)) + 10.0 * cp.sum_squares(y)
        prob = cp.Problem(cp.Minimize(obj), cons)
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"pelvis wobble QP: {prob.status}")
        dy = np.asarray(y.value)
        dy[np.linalg.norm(dy, axis=1) < 1e-7] = 0.0
        for t in np.flatnonzero(np.any(dy != 0, axis=1)):
            out[t] = apply(t, out[t], dy[t])
    turn = np.array([Rot.from_quat(out[t, [4, 5, 6, 3]]).inv() * Rot.from_quat(q[t, [4, 5, 6, 3]]) for t in range(T)])
    return out, np.array([r.magnitude() for r in turn])


def limit_joint_acc(q, q0, free, dt, half=6):
    """Joint-space clean-up of the frame-to-frame accelerations that the edit pushed over the clip's own maximum for
    that joint: in a window of up to +-half frames around such a frame, inside the frames where the joint may move
    (free[t, j]: e.g. not a stance frame of its leg), the closest trajectory (least squares) whose second differences
    stay within the clip's maximum; the frames around the window are kept. Returns the new joints and the windows."""
    out = q.copy()
    T, n = q.shape
    bound = np.abs(np.diff(q0, 2, axis=0)).max(0) * (1 + 1e-9)
    done = []
    for j in range(n):
        over = np.flatnonzero(np.abs(np.diff(out[:, j], 2)) > bound[j]) + 1  # centre frames
        for t in over:
            if np.abs(out[t - 1, j] - 2 * out[t, j] + out[t + 1, j]) <= bound[j]:
                continue  # fixed by an earlier window
            a, b = t, t
            while a > 1 and free[a - 1, j] and t - a < half:
                a -= 1
            while b < T - 2 and free[b + 1, j] and b - t < half:
                b += 1
            if not free[t, j] or b - a < 2:
                continue
            x = cp.Variable(b - a + 1)
            full = cp.hstack([out[a - 1, j], x, out[b + 1, j]])
            prob = cp.Problem(cp.Minimize(cp.sum_squares(x - out[a:b + 1, j])), [cp.abs(cp.diff(full, 2)) <= bound[j]])
            prob.solve(solver=cp.CLARABEL)
            if prob.status not in ("optimal", "optimal_inaccurate"):
                continue
            out[a:b + 1, j] = np.asarray(x.value)
            done.append((j, a, b))
    return out, done


def arm_window_qp(q, cols, a, b, bounds, lims, iters=8):
    """Fallback clean-up of an arm's joints `cols` (shoulder pitch / roll, elbow of one side) in frames a..b
    (neighbours a-1, b+1 kept) when the plain per-joint least-squares smoothing breaks a check: the closest
    trajectories with second differences <= bounds (per joint) and, per frame, the forearm / hand self-clearance, the
    lowest arm geom and the static waist-pitch load linearised (finite differences in each joint) as constraints;
    re-linearised until the exact checks hold. lims = (self_min, floor_min, load_max per frame). Returns the new
    values (frames x joints) or None."""
    self_min, floor_min, load_max = lims
    m = G["m"]
    n = b - a + 1
    X_in = q[a:b + 1][:, cols].copy()
    X = X_in.copy()

    def meas(qq):
        d = kin(qq)
        sa = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None) for g1, g2 in G["pairs_arm"])
        hz = min(lowest_z(m, d, g) for s in SIDES for g in G["arm_geoms"][s])
        return np.array([sa, hz, abs(wp_torque(qq))])

    for it in range(iters):
        rows, allok = [], True
        for i, t in enumerate(range(a, b + 1)):
            qq = q[t].copy()
            qq[cols] = X[i]
            v0 = meas(qq)
            gr = np.zeros((3, len(cols)))
            for k, c in enumerate(cols):
                q2 = qq.copy()
                q2[c] += 1e-5
                gr[:, k] = (meas(q2) - v0) / 1e-5
            allok &= bool(v0[0] >= self_min and v0[1] >= floor_min and v0[2] <= load_max[t])
            rows.append((i, gr, v0))
        acc_ok = all(np.abs(np.diff(np.r_[q[a - 1, c], X[:, k], q[b + 1, c]], 2)).max() <= bounds[k] * (1 + 1e-6)
                     for k, c in enumerate(cols))
        if allok and acc_ok and it > 0:
            return X
        Y = cp.Variable((n, len(cols)))
        cons = []
        for k, c in enumerate(cols):
            full = cp.hstack([q[a - 1, c], Y[:, k], q[b + 1, c]])
            cons.append(cp.abs(cp.diff(full, 2)) <= bounds[k])
        for i, gr, v0 in rows:
            dY = Y[i] - X[i]
            cons += [v0[0] + gr[0] @ dY >= self_min + 2e-4, v0[1] + gr[1] @ dY >= floor_min + 2e-4,
                     v0[2] + gr[2] @ dY <= load_max[a + i] - 1e-4, cp.abs(dY) <= 0.05]
        prob = solve_qp(cp.Problem(cp.Minimize(cp.sum_squares(Y - X_in)), cons))
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return None
        X = np.asarray(Y.value).copy()
    return None


def stance_phases(low, heel, c, opts, dt):
    """Stance phases of one foot: contact (lowest sole point < contact) and slow (SG9 sole-centre 3-D speed < v_slow);
    contact gaps of <= gap frames with < gap_xy xy motion merged; then the heel-off before a step (heel rising faster
    than heel_rate per frame, SG5, and higher than heel_off) is cut from the end of a run and the heel strike (heel
    still coming down that fast) from its start, so a stance phase holds only the flat-foot part; runs shorter than
    min_run dropped."""
    T = len(low)
    cs = savgol_filter(c, 9, 2, axis=0, mode="interp")
    v3 = np.linalg.norm(np.gradient(cs, dt, axis=0), axis=1)
    hr = savgol_filter(heel, 5, 2, deriv=1, axis=0, mode="interp")  # heel height rate (m / frame)
    contact = low < opts["contact"]
    st = contact & (v3 < opts["v_slow"])
    rr = runs(st)
    for (a0, b0), (a1, b1) in zip(rr[:-1], rr[1:]):
        if a1 - b0 - 1 <= opts["gap"] and contact[b0:a1 + 1].all() and np.linalg.norm(c[a1, :2] - c[b0, :2]) < opts["gap_xy"]:
            st[b0:a1 + 1] = True
    for a, b in runs(st):
        b1 = b
        while b1 > a and b1 < T - 1 and hr[b1] > opts["heel_rate"] and heel[b1] > opts["heel_off"]:
            b1 -= 1
        a1 = a
        while a1 < b1 and a1 > 0 and hr[a1] < -opts["heel_rate"] and heel[a1] > opts["heel_off"]:
            a1 += 1
        st[a:a1] = False
        st[b1 + 1:b + 1] = False
    for a, b in runs(st):
        if b - a + 1 < opts["min_run"]:
            st[a:b + 1] = False
    return st, v3


def blend_weights(st, ramp):
    """Per frame: phase index (or -1), weight and base frame. Weight 1 inside a phase; outside it a C2 ramp to 0 over
    up to `ramp` frames, never past half the gap to the neighbouring phase; the base frame of a ramp frame is the
    phase's first (ramp in) or last (ramp out) frame."""
    T = len(st)
    ph = runs(st)
    idx = np.full(T, -1)
    w = np.zeros(T)
    base = np.full(T, -1)
    for k, (a, b) in enumerate(ph):
        idx[a:b + 1] = k
        w[a:b + 1] = 1.0
        base[a:b + 1] = np.arange(a, b + 1)
        prev_b = ph[k - 1][1] if k > 0 else None
        next_a = ph[k + 1][0] if k + 1 < len(ph) else None
        n_l = ramp if prev_b is None else min(ramp, (a - prev_b - 1) // 2)
        n_r = ramp if next_a is None else min(ramp, (next_a - b - 1) // 2)
        for j in range(1, n_l + 1):
            if a - j >= 0:
                idx[a - j], w[a - j], base[a - j] = k, 1.0 - smootherstep(j / (n_l + 1)), a
        for j in range(1, n_r + 1):
            if b + j < T:
                idx[b + j], w[b + j], base[b + j] = k, 1.0 - smootherstep(j / (n_r + 1)), b
    return ph, idx, w, base


# ----------------------------------------------------------------------------------------------------------------------
# clip I/O (converter conventions)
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
    """Root and joint velocities exactly as convert_data_format_mj.py computes them."""
    lin = np.gradient(qpos[:, :3], dt, axis=0)
    rq = qpos[:, 3:7]
    omega = quat_to_rotvec(quat_mul(rq[2:], rq[:-2] * np.array([1, -1, -1, -1]))) / (2 * dt)
    omega = np.concatenate([omega[:1], omega, omega[-1:]], 0)
    dof = np.gradient(qpos[:, 7:], dt, axis=0)
    return np.concatenate([lin, omega, dof], 1)


# ----------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("motion")
    ap.add_argument("out")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--contact", type=float, default=0.015, help="stance: lowest sole point below this (m)")
    ap.add_argument("--v-slow", type=float, default=0.15, help="stance: SG9 sole-centre 3-D speed below this (m/s)")
    ap.add_argument("--gap", type=int, default=8, help="merge stance runs separated by <= this many contact frames")
    ap.add_argument("--gap-xy", type=float, default=0.03, help="... if the sole centre moved less than this (m)")
    ap.add_argument("--min-run", type=int, default=6, help="drop stance runs shorter than this (frames)")
    ap.add_argument("--heel-rate", type=float, default=0.0015, help="heel-off / heel-strike: heel rate (m per frame)")
    ap.add_argument("--heel-off", type=float, default=0.003, help="heel-off / heel-strike: heel height above (m)")
    ap.add_argument("--ramp", type=int, default=12, help="C2 blend from the pinned to the original foot pose (frames)")
    ap.add_argument("--lift-smooth", type=float, default=300.0, help="jerk weight of the penetration lift")
    ap.add_argument("--leg-clearance", type=float, default=0.004, help="left-right leg capsules, swing foot pushed (m)")
    ap.add_argument("--push-smooth", type=float, default=3000.0, help="jerk weight of the swing-foot push")
    ap.add_argument("--com-margin", type=float, default=0.04,
                    help="static CoM inside the support in the stoops (m; 4 cm: about a fifth of the sole length behind "
                         "the toe line, so a ~2 deg forward tracking sag does not tip the robot onto its toes)")
    ap.add_argument("--com-margin-step", type=float, default=0.02,
                    help="... in the other stoop frames with a stance foot and both feet down (a step: one foot in its heel-off "
                         "/ landing ramp, the 1-cm support is narrow there) (m)")
    ap.add_argument("--hold-min", type=int, default=10,
                    help="--com-margin applies in runs of at least this many frames with both feet in stance (holds)")
    ap.add_argument("--no-shift", action="store_true",
                    help="no backward root shift (feet / knee / arms only; the input for the lean-back builder)")
    ap.add_argument("--zmp-iters", type=int, default=5, help="passes of the dynamic (SG21 ZMP) schedule refinement")
    ap.add_argument("--zmp-margin", type=float, default=0.015,
                    help="dynamic ZMP (SG21 full inverse dynamics) this far inside the 1-cm support in the stoop "
                         "double-support frames; elsewhere no worse than min(this, the clip's - --zmp-worse) (m)")
    ap.add_argument("--zmp-worse", type=float, default=0.005, help="see --zmp-margin (m)")
    ap.add_argument("--zmp-tol", type=float, default=0.002, help="extra ZMP margin aimed for in the QP (m)")
    ap.add_argument("--zmp-trust", type=float, default=0.08, help="largest schedule change per ZMP pass (m)")
    ap.add_argument("--zmp-stoops", type=int, nargs=2, default=[104, 210],
                    help="the stoop frames for the ZMP margin: <= first and >= second (as the physics verification)")
    ap.add_argument("--shift-zone", type=int, nargs=2, default=[112, 198],
                    help="the backward shift may be non-zero in frames <= first and >= second (the stoop-1 shift has "
                         "to be back to zero early in the carry's first stance, left 110-136, whose flat foot is already "
                         "at the hip-roll / ankle limits with the clip's root)")
    ap.add_argument("--shift-area", type=float, default=1.0, help="ZMP schedule QP: weight of the area (per cm frame)")
    ap.add_argument("--shift-accw", type=float, default=20.0,
                    help="ZMP schedule QP: weight of the squared acceleration (per (m/s2)^2 frame)")
    ap.add_argument("--shift-jerkw", type=float, default=0.05,
                    help="ZMP schedule QP: weight of the squared jerk (per (m/s3)^2 frame)")
    ap.add_argument("--com-tol", type=float, default=0.0005, help="extra margin aimed for in the per-frame bisection (m)")
    ap.add_argument("--max-shift", type=float, default=0.20, help="largest backward root shift tried (m)")
    ap.add_argument("--keep-carry", type=int, nargs=2, default=[113, 197],
                    help="frames of the carry (no CoM shift there; the stoops are the frames outside)")
    ap.add_argument("--shift-smooth", type=float, default=3e4, help="jerk weight of the root-shift schedule")
    ap.add_argument("--shift-ramp", type=int, default=40, help="longest ramp in / out of the root-shift schedule (frames)")
    ap.add_argument("--shift-acc", type=float, default=1.0, help="largest acceleration of the root-shift schedule (m/s2)")
    ap.add_argument("--soft-w", type=float, default=0.01, help="weight of sole pitch / roll in the limit-bound leg solve")
    ap.add_argument("--flat-tol", type=float, default=1.0, help="sole tilt allowed in stance before a pin is adjusted (deg)")
    ap.add_argument("--pin-yaw", type=float, default=6.0, help="largest pin turn for a limit-bound phase (deg)")
    ap.add_argument("--pin-lat", type=float, default=10.0, help="largest lateral pin move for a limit-bound phase (mm)")
    ap.add_argument("--knee-min", type=float, default=10.0, help="IK keeps the knee bent at least this much (deg)")
    ap.add_argument("--knee-ok", type=float, default=13.0,
                    help="knee kept at least this bent (deg; the clip's min is 15.1): pin search preference, and the "
                         "root drops by the smallest smooth amount where a leg cannot reach its foot target otherwise")
    ap.add_argument("--trunk-min", type=float, default=0.001,
                    help="torso / thigh capsules (training shapes) at least this far apart (m) ...")
    ap.add_argument("--trunk-keep", type=float, default=0.003,
                    help="... and not closer than the clip's own distance below this (m); root lifted where needed")
    ap.add_argument("--trunk-tol", type=float, default=0.0005, help="extra torso / thigh clearance aimed for (m)")
    ap.add_argument("--z-acc", type=float, default=1.0, help="largest acceleration of the root lift / drop (m/s2)")
    ap.add_argument("--load-aim", type=float, default=0.005,
                    help="arm lift: each moved arm lowers the static waist-pitch load by at least this (Nm)")
    ap.add_argument("--load-w", type=float, default=300.0, help="arm lift: weight of the waist-load constraint (per Nm)")
    ap.add_argument("--hand-clearance", type=float, default=0.025, help="lowest arm geom above the floor (m)")
    ap.add_argument("--hand-aim", type=float, default=0.0275, help="arm IK aims for this clearance (m)")
    ap.add_argument("--self-clearance", type=float, default=0.004, help="arm IK: arm from legs/pelvis/torso/arm (m)")
    ap.add_argument("--arm-reg", type=float, default=0.3, help="arm IK weight on the joint change")
    ap.add_argument("--hand-smooth", type=float, default=3e3, help="jerk weight of the hand lift schedule")
    ap.add_argument("--arm-smooth", type=float, default=2.0, help="Gaussian sigma for the arm offsets (frames)")
    ap.add_argument("--root-acc", type=float, default=4.0,
                    help="cap on the root's frame-to-frame acceleration per axis (m/s2; 0: off)")
    ap.add_argument("--pelvis-acc", type=float, default=65.0,
                    help="cap on the pelvis's frame-to-frame angular acceleration (rad/s2; 0: off; the clip peaks at 88.5, "
                         "the G1 reference's p99 / max are 59 / 72); the waist yaw / roll keep the torso orientation")
    ap.add_argument("--acc-clean", type=int, default=1, help="joint-space acceleration clean-up (1) or not (0)")
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    ap.add_argument("--schedule-out", default=None)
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
    opts = dict(contact=a.contact, v_slow=a.v_slow, gap=a.gap, gap_xy=a.gap_xy, min_run=a.min_run, soft_w=a.soft_w,
                heel_rate=a.heel_rate, heel_off=a.heel_off, leg_target=a.leg_clearance, knee_min=a.knee_min,
                com_margin=a.com_margin, com_tol=a.com_tol, max_shift=a.max_shift, self_ik=a.self_clearance,
                arm_reg=a.arm_reg, knee_ok=a.knee_ok, trunk_tol=a.trunk_tol, load_aim=a.load_aim, load_w=a.load_w,
                shift_acc=a.shift_acc, zmp_trust=a.zmp_trust, shift_area=a.shift_area, shift_accw=a.shift_accw,
                shift_jerkw=a.shift_jerkw)
    setup(src, str(repo / TRAIN_MJCF), opts)
    names = G["names"]
    G["q0_ref"] = q0.copy()
    G["tau0"] = np.array([wp_torque(q0[t]) for t in range(T)])  # signed static waist-pitch torque of the clip
    G["s"], G["dz"], G["up"], G["u"] = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros((T, 3))
    trunk0 = np.array([trunk_dist(q0[t]) for t in range(T)])
    G["trunk_req"] = np.maximum(a.trunk_min, np.minimum(a.trunk_keep, trunk0))
    G["q0_arm"] = None  # per frame below
    G["root0"] = cap_root_acc(q0[:, :3], a.root_acc, dt) if a.root_acc > 0 else q0[:, :3].copy()
    if a.pelvis_acc > 0:
        q0c, turn = cap_pelvis_wobble(q0, a.pelvis_acc, dt)
    else:
        q0c, turn = q0.copy(), np.zeros(T)
    wcols = [G["qi"][f"waist_{j}_joint"] for j in ("yaw", "roll", "pitch")]
    dr = G["root0"] - q0[:, :3]
    print(f"[feet] pelvis wobble cap {a.pelvis_acc:.0f} rad/s2: frames {np.flatnonzero(turn > 0).tolist()} turned by up to "
          f"{np.degrees(turn.max()):.3f} deg (waist yaw / roll / pitch change up to "
          f"{np.round(np.degrees(np.abs(q0c[:, wcols] - q0[:, wcols]).max(0)), 3).tolist()} deg; torso orientation kept)")
    print(f"[feet] root jitter cap {a.root_acc:.1f} m/s2: {int((np.abs(dr).max(1) > 0).sum())} frames moved, max "
          f"{np.abs(dr).max() * 1000:.2f} mm (x/y/z {np.round(np.abs(dr).max(0) * 1000, 2)}); root acc max "
          f"{np.round(np.abs(np.diff(q0[:, :3], 2, axis=0)).max(0) / dt**2, 1)} -> "
          f"{np.round(np.abs(np.diff(G['root0'], 2, axis=0)).max(0) / dt**2, 1)} m/s2")

    def pool():
        return mp.get_context("fork").Pool(a.workers)  # forked after G is updated: workers see the current state

    def pmap(fn, items):
        with pool() as p:
            return p.map(fn, items)

    # ---- 1. original feet, stance phases, pinned poses, ramps ----
    F0 = {s: [] for s in SIDES}
    for t in range(T):
        d = kin(q0[t])
        for s in SIDES:
            F0[s].append(foot_state(d, s))
    clipf, G["pins"], G["phase_runs"], G["pin_off"] = {}, {}, {}, {}
    print(f"[feet] {a.motion}: {T} frames")
    for s in SIDES:
        cf = dict(low=np.array([f["bottom"].min() for f in F0[s]]), heel=np.array([f["bottom"][G["heel_pts"]].min() for f in F0[s]]),
                  c=np.array([f["c"] for f in F0[s]]), yaw=np.unwrap(np.array([f["yaw"] for f in F0[s]])),
                  R=np.array([f["R"] for f in F0[s]]), p=np.array([f["p"] for f in F0[s]]))
        cf["st"], _ = stance_phases(cf["low"], cf["heel"], cf["c"], opts, dt)
        cf["ph"], cf["idx"], cf["w"], cf["base"] = blend_weights(cf["st"], a.ramp)
        clipf[s] = cf
        G["phase_runs"][s] = cf["ph"]
        G["pins"][s] = [(np.median(cf["c"][p0:p1 + 1, :2], 0), float(np.median(cf["yaw"][p0:p1 + 1]))) for p0, p1 in cf["ph"]]
        G["pin_off"][s] = [(0.0, 0.0) for _ in cf["ph"]]
        print(f"  {s} stance phases: " + ", ".join(f"{p0}-{p1}" for p0, p1 in cf["ph"]) + f" ({int(cf['st'].sum())} frames)")
        for (p0, p1), (cxy, yk) in zip(cf["ph"], G["pins"][s]):
            sl = slice(p0, p1 + 1)
            print(f"    {p0:3d}-{p1:3d}: original sole-centre drift from the pin max "
                  f"{np.linalg.norm(cf['c'][sl, :2] - cxy, axis=1).max() * 100:.1f} cm, yaw {np.degrees(cf['yaw'][sl].min() - yk):+.1f}.."
                  f"{np.degrees(cf['yaw'][sl].max() - yk):+.1f} deg from the pin, lowest point {cf['low'][sl].min() * 1000:.1f}.."
                  f"{cf['low'][sl].max() * 1000:.1f} mm, heel up to {cf['heel'][sl].max() * 1000:.1f} mm")
    G["push"] = {s: np.zeros((T, 3)) for s in SIDES}

    def rebuild_targets(verbose=False):
        """Foot targets from the pins (stance: flat at the pin; ramps: the clip's sole centre plus the offset that takes
        it onto the pin at the phase's end frame, scaled by the weight, so the foot leaves / reaches the pin with the
        clip's own motion; orientation: on the ramp out the turn of that end frame, scaled, on top of the clip's own
        heel rise; on the ramp in a slerp from the clip's orientation to the flat pin) and the penetration lift outside
        stance."""
        foot_T, lift = {}, {}
        for s in SIDES:
            cf = clipf[s]
            dr = G["root0"] - q0[:, :3]  # the root-jitter cap, applied to the whole body: feet outside stance move with it
            P, R = cf["p"] + dr, cf["R"].copy()
            for t in range(T):
                k = cf["idx"][t]
                if k < 0:
                    continue
                pk, Rk = pin_pose(s, k, *G["pin_off"][s][k])
                ck, tb, w = pk + Rk @ G["cl"], cf["base"][t], cf["w"][t]
                if t > tb:  # ramp out (heel-off): the base frame's turn, scaled, on top of the clip's own heel rise
                    Dw = Rot.from_rotvec(w * Rot.from_matrix(Rk @ cf["R"][tb].T).as_rotvec()).as_matrix()
                    R[t] = Dw @ cf["R"][t]
                else:  # ramp in (landing, the clip's foot still turning): straight towards the flat pin
                    R[t] = cf["R"][t] @ Rot.from_rotvec(w * Rot.from_matrix(cf["R"][t].T @ Rk).as_rotvec()).as_matrix()
                # sole centre: clip (root jitter removed) + the base frame's offset to the pin, scaled
                P[t] = cf["c"][t] + dr[t] + w * (ck - cf["c"][tb] - dr[tb]) - R[t] @ G["cl"]
            foot_T[s] = dict(p=P, R=R, stance=cf["st"], w=cf["w"], idx=cf["idx"])
            need = np.array([max(0.0, -((P[t] + G["ends"][s] @ R[t].T)[:, 2] - G["rad"][s]).min()) for t in range(T)])
            need[cf["st"]] = 0.0
            lift[s] = smooth_upper(need, cf["st"], a.lift_smooth)
            if verbose:
                print(f"  {s} lift outside stance: {int((need > 0).sum())} frames need it (max {need.max() * 1000:.1f} mm), "
                      f"lift max {lift[s].max() * 1000:.1f} mm over {int((lift[s] > 0).sum())} frames")
        G["foot_T"], G["lift"] = foot_T, lift

    def stance_tilts(q):
        return {s: np.array([tilt_total(foot_state(kin(q[t]), s)["R"]) if clipf[s]["st"][t] else 0.0 for t in range(T)])
                for s in SIDES}

    def refine_pins(q, label):
        """Phases whose flat sole is out of reach (joint limits) in some frame: the pin is turned (yaw) and / or moved
        along the foot's lateral axis by the smallest grid offset that makes the sole flat (<= --flat-tol) in every
        frame of the phase, else by the one with the least largest tilt."""
        G["qbase"] = q
        tl = stance_tilts(q)
        changed = False
        grid = [(np.radians(dy), dl * 1e-3) for dy in np.arange(-a.pin_yaw, a.pin_yaw + 0.1, 2)
                for dl in np.arange(-a.pin_lat, a.pin_lat + 0.1, 5)]
        for s in SIDES:
            for k, (p0, p1) in enumerate(G["phase_runs"][s]):
                worst = tl[s][p0:p1 + 1].max()
                if worst <= a.flat_tol:
                    continue
                cur = G["pin_off"][s][k]
                cands = [(cur[0] + dy, cur[1] + dl) for dy, dl in grid
                         if abs(cur[0] + dy) <= np.radians(a.pin_yaw) + 1e-9 and abs(cur[1] + dl) <= a.pin_lat * 1e-3 + 1e-9]
                vals = pmap(phase_eval, [(s, k, dy, dl) for dy, dl in cands])
                size = [abs(dy) / np.radians(4) + abs(dl) / 0.01 for dy, dl in cands]
                # flat everywhere with the knee kept off the guard (--knee-ok), smallest offset; else least tilt
                pen = [v[0] + 0.3 * max(0.0, a.knee_ok - v[2]) for v in vals]
                okc = [i for i, v in enumerate(vals) if v[0] <= a.flat_tol and v[2] >= a.knee_ok]
                i = min(okc, key=lambda j: size[j]) if okc else min(range(len(cands)), key=lambda j: (round(pen[j], 1), size[j]))
                i0 = cands.index(cur) if cur in cands else None
                # adopted when it lowers the largest tilt (and knee shortfall) and does not tilt the phase more on average
                take = cands[i] != cur and (i0 is None or (pen[i] < pen[i0] - 0.05 and vals[i][1] <= vals[i0][1] + 0.05))
                print(f"  {label}: {s} phase {p0}-{p1}: sole tilt up to {worst:.2f} deg (limit-bound); best pin turned "
                      f"{np.degrees(cands[i][0]):+.0f} deg, moved {cands[i][1] * 1000:+.0f} mm laterally -> tilt up to "
                      f"{vals[i][0]:.2f} deg (mean {vals[i][1]:.2f}), knee >= {vals[i][2]:.1f} deg"
                      + (f"; current pin {np.degrees(cur[0]):+.0f} deg / {cur[1] * 1000:+.0f} mm: {vals[i0][0]:.2f} deg "
                         f"(mean {vals[i0][1]:.2f}), knee >= {vals[i0][2]:.1f}" if i0 is not None else "")
                      + ("; adopted" if take else "; kept the current pin"))
                if take:
                    G["pin_off"][s][k] = cands[i]
                    changed = True
        return changed

    rebuild_targets(verbose=True)

    # ---- 2. legs on the foot targets with the clip's root; pins adjusted where the flat sole is out of reach ----
    G["qbase"] = q0c.copy()
    res = pmap(build_frame, range(T))
    q1 = np.array([r[0] for r in res])
    print("  legs on the fixed feet (clip root): limit-bound (soft) solves "
          + ", ".join(f"{s} {sum(r[1][s][1] for r in res)}" for s in SIDES))
    if refine_pins(q1, "pins (clip root)"):
        rebuild_targets()
        G["qbase"] = q0c.copy()
        res = pmap(build_frame, range(T))
        q1 = np.array([r[0] for r in res])

    # ---- 3. swing foot pushed away from the other leg where they come closer than --leg-clearance ----
    def swing_push():
        """Legs on the targets without any push, then the swing-foot push where needed; returns the legs."""
        G["push"] = {s: np.zeros((T, 3)) for s in SIDES}
        G["qbase"] = q0c.copy()
        qcur = np.array([r[0] for r in pmap(build_frame, range(T))])
        G["qbase"] = qcur
        dist1 = np.array([leg_dist(x) for x in qcur])
        dist0 = np.array([leg_dist(x) for x in q0])
        jobs = []
        for r0, r1 in runs(dist1 < a.leg_clearance):
            wl, wr = G["foot_T"]["left"]["w"][r0:r1 + 1].mean(), G["foot_T"]["right"]["w"][r0:r1 + 1].mean()
            mover = "left" if wl < wr else "right"
            other = "right" if mover == "left" else "left"
            if np.any(G["foot_T"][mover]["w"][r0:r1 + 1] >= 1.0):
                print(f"  WARNING: legs closer than {a.leg_clearance * 1000:.0f} mm in {r0}-{r1} with both feet in stance")
                continue
            yv = np.mean([G["foot_T"][other]["R"][t][:2, 1] for t in range(r0, r1 + 1)], 0)
            n = np.r_[yv / np.linalg.norm(yv), 0.0] * (1.0 if mover == "left" else -1.0)  # away from the other foot
            jobs += [(t, mover, n) for t in range(r0, r1 + 1)]
            print(f"  legs closer than {a.leg_clearance * 1000:.0f} mm in {r0}-{r1} (min {dist1[r0:r1 + 1].min() * 1000:.1f} mm, "
                  f"clip {dist0[r0:r1 + 1].min() * 1000:.1f} mm): {mover} (swing) foot pushed along ({n[0]:+.2f}, {n[1]:+.2f})")
        if not jobs:
            return qcur
        e = pmap(min_push, jobs)
        for s in SIDES:
            need, dirs = np.zeros(T), np.zeros((T, 3))
            for (t, mv, n), v in zip(jobs, e):
                if mv == s:
                    need[t] = 0.04 if np.isnan(v) else max(v, 1e-4)
                    dirs[t] = n
            if not need.any():
                continue
            prof = smooth_upper(need, G["foot_T"][s]["w"] >= 1.0, a.push_smooth)
            for r0, r1 in runs(prof > 0):  # one direction per push episode
                k = [t for t in range(r0, r1 + 1) if need[t] > 0]
                nn = dirs[k].mean(0) if k else dirs[need > 0].mean(0)
                G["push"][s][r0:r1 + 1] = prof[r0:r1 + 1, None] * (nn / np.linalg.norm(nn))[None]
            print(f"  {s} swing-foot push: up to {prof.max() * 1000:.1f} mm over {int((prof > 0).sum())} frames")
        G["qbase"] = q0c.copy()
        return np.array([r[0] for r in pmap(build_frame, range(T))])

    q1 = swing_push()

    # ---- 4. arms (floor only, legs of step 2/3) so that the CoM step sees them ----
    G["q0_arm"] = None

    def arm_stage(qlegs, label):
        G["qlegs"] = qlegs
        floor = {s: np.full(T, -1.0) for s in SIDES}
        hz = np.zeros((T, 2))
        for t in range(T):
            q = qlegs[t].copy()
            for s in SIDES:
                q[G["arm_cols"][s]] = q0[t, G["arm_cols"][s]]
            d = kin(q)
            hz[t] = [min(lowest_z(G["m"], d, g) for g in G["arm_geoms"][s]) for s in SIDES]
        for i, s in enumerate(SIDES):
            need = np.maximum(0.0, a.hand_aim - hz[:, i])
            lift_h = smooth_upper(need, np.zeros(T, bool), a.hand_smooth)
            floor[s] = np.where(lift_h > 0, hz[:, i] + lift_h, -1.0)
            print(f"  {label}: {s} arm lowest geom min {hz[:, i].min() * 100:.1f} cm, {int((need > 0).sum())} frames below "
                  f"{a.hand_aim * 100:.2f} cm; lift up to {lift_h.max() * 100:.1f} cm over {int((lift_h > 0).sum())} frames")
        G["arm_floor"] = floor
        arms = np.array(pmap(arm_frame, range(T)))
        cols = [c for s in SIDES for c in G["arm_cols"][s]]
        if a.arm_smooth > 0:  # Gaussian smoothing of the arm offsets from the clip (removes kinks where a hinge engages)
            half = int(np.ceil(4 * a.arm_smooth))
            ker = np.exp(-0.5 * (np.arange(-half, half + 1) / a.arm_smooth) ** 2)
            ker /= ker.sum()
            off = arms - q0[:, cols]
            off = np.stack([np.convolve(np.pad(off[:, j], half, mode="edge"), ker, mode="valid") for j in range(off.shape[1])], 1)
            rng = np.concatenate([G["arm_rng"][s] for s in SIDES])
            arms = np.clip(q0[:, cols] + off, rng[:, 0], rng[:, 1])
        q = qlegs.copy()
        q[:, cols] = arms
        # where the smoothing gave back clearance: smallest further change (from the smoothed angles)
        fix = [t for t in range(T) if arm_violation(q[t], a.hand_clearance + 0.0005, 0.0031, t) > 0]
        if fix:
            G["qlegs"] = q
            G["arm_floor"] = {s: np.full(T, a.hand_clearance + 0.001) for s in SIDES}
            keep = G["q0"]
            G["q0"] = q  # regularise towards the smoothed arms
            G["opts"]["self_ik"] = 0.0032
            arms2 = pmap(arm_frame, fix)
            G["q0"], G["opts"]["self_ik"] = keep, a.self_clearance
            for t, x in zip(fix, arms2):
                q[t, cols] = x
            print(f"  {label}: {len(fix)} frames re-projected after the smoothing")
        return q


    # ---- 5. CoM: backward root shift in the stoops, first from the static CoM (per-frame bisection), then re-solved
    #         with the dynamics (SG21 inverse-dynamics ZMP, linearised schedule QP); pins re-checked with the shifted
    #         root ----
    stoop = np.ones(T, bool)
    stoop[a.keep_carry[0]:a.keep_carry[1] + 1] = False
    zone = np.zeros(T, bool)  # frames where the shift may be non-zero (the stoop-1 shift unwinds in the carry)
    zone[:a.shift_zone[0] + 1] = True
    zone[a.shift_zone[1]:] = True
    zst = np.zeros(T, bool)  # stoop frames of the ZMP margin
    zst[:a.zmp_stoops[0] + 1] = True
    zst[a.zmp_stoops[1]:] = True
    Aop = sg_acc_operator(T, dt)
    Z0 = zmp_traj(q0, dt)[0]
    zm0 = np.array([hull_margin(support_hull_pts(kin(q0[t])), Z0[t]) for t in range(T)])

    def z_loop(q2, upmin, dzmin):
        """Root lift where the torso comes closer to a thigh than trunk_req (moving the pelvis back flexes the hips),
        root drop where a leg cannot reach its foot target with the knee >= knee_ok (a stance foot held flat at the end
        of its phase while the clip already lifts the heel): smallest per-frame values, smooth envelopes."""
        res = None
        for _ in range(3):
            tl2 = np.array([trunk_dist(x) for x in q2])
            kn2 = np.array([min(knee_deg(x, s) for s in SIDES) for x in q2])
            t_up = [t for t in range(T) if tl2[t] < G["trunk_req"][t] - 1e-9]
            t_dz = [t for t in range(T) if kn2[t] < a.knee_ok - 1e-9]
            if not t_up and not t_dz:
                break
            if t_up:
                v = np.array(pmap(min_up, t_up))
                if np.isnan(v).any():
                    print(f"  WARNING: no root lift up to 4 cm clears the torso in frames {np.array(t_up)[np.isnan(v)]}")
                upmin[t_up] = np.maximum(upmin[t_up], np.nan_to_num(v, nan=0.04))
                G["up"] = envelope(upmin, np.ones(T, bool), a.shift_smooth, a.shift_ramp, a.z_acc * dt**2)
            if t_dz:
                v = np.array(pmap(min_drop, t_dz))
                if np.isnan(v).any():
                    print(f"  WARNING: no root drop up to 3 cm keeps the knee >= {a.knee_ok} deg in frames "
                          f"{np.array(t_dz)[np.isnan(v)]}")
                dzmin[t_dz] = np.maximum(dzmin[t_dz], np.nan_to_num(v, nan=0.0))
                G["dz"] = envelope(dzmin, np.ones(T, bool), a.shift_smooth, a.shift_ramp, a.z_acc * dt**2)
            print(f"    torso / thigh closer than required in {len(t_up)} frames, knee < {a.knee_ok:.0f} deg in "
                  f"{len(t_dz)} frames: root lift max {G['up'].max() * 1000:.1f} mm (non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["up"] > 0)) or "none")
                  + f"), drop max {G['dz'].max() * 1000:.1f} mm (non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["dz"] > 0)) or "none") + ")")
            res = pmap(build_frame, range(T))
            q2 = np.array([r[0] for r in res])
        if res is not None:
            print("    legs: soft (limit-bound) solves " + ", ".join(f"{s} {sum(r[1][s][1] for r in res)}" for s in SIDES)
                  + f"; worst hard residual {max(r[1][s][0] for r in res for s in SIDES):.1e}")
        return q2

    def static_state(q3):
        meas3 = pmap(measure_frame, list(q3))
        m3 = np.array([mm["margin"] for mm in meas3])
        tl3 = np.array([mm["self_trunk"] for mm in meas3])
        kn3 = np.array([min(mm[f"{s}_knee"] for s in SIDES) for mm in meas3])
        z_short = int((tl3 < G["trunk_req"] - 1e-9).sum() + (kn3 < a.knee_ok - 1e-9).sum())
        return meas3, m3, tl3, kn3, z_short

    def zmp_state(q3):
        """SG21 ZMP of the clip q3, its margin in the 1-cm support, the per-frame requirement and the support."""
        Zk, Vk, Ak = zmp_traj(q3, dt)
        sup = [support_info(x) for x in q3]
        zm = np.array([hull_margin(p, z) if e is not None else np.nan for (p, e, _), z in zip(sup, Zk)])
        ds = np.array([b for _, _, b in sup])
        base = np.minimum(a.zmp_margin, np.nan_to_num(zm0, nan=a.zmp_margin) - a.zmp_worse)
        if zmA is not None:  # outside the stoops: where the feet fix alone (no shift) is already below, the shift may
            base = np.minimum(base, np.nan_to_num(zmA, nan=np.inf) - 0.002)  # not make it worse by more than 2 mm
        zreq = np.where(zst & ds, a.zmp_margin, base)
        return Zk, Vk, Ak, sup, zm, ds, zreq

    zmA = None  # SG21 ZMP margin of the clip with the fixed feet and no shift (set per outer pass)
    zmA_st = None  # ... against the stance foot alone in the single-stance frames

    def single_stance():
        """Frames with one foot in a stance phase while the other is in swing (ramp weight < 0.5), and that stance
        foot: the 1-cm support there may include the swing foot hovering a few mm above the floor, which carries no
        load (and the stance ankle the whole moment)."""
        out = {}
        for i, s_ in enumerate(SIDES):
            o_ = SIDES[1 - i]
            m_ = G["foot_T"][s_]["stance"] & ~G["foot_T"][o_]["stance"] & (G["foot_T"][o_]["w"] < 0.5)
            for t in np.flatnonzero(m_):
                out[int(t)] = s_
        return out

    def stance_pts(q, s_):
        f = foot_state(kin(q), s_)
        return f["pts"][:, :2]
    zmp_log, zmp_hist = [], []
    slack = np.zeros(T)
    for outer in range(3):
        qA = arm_stage(q1, "arms (clip root)")
        measA = pmap(measure_frame, list(qA))
        both_down = np.array([all(mm[f"{s}_low"] < SUPPORT_Z for s in SIDES) for mm in measA])
        any_stance = G["foot_T"]["left"]["stance"] | G["foot_T"]["right"]["stance"]
        req = stoop & any_stance & both_down  # frames where the static CoM must be >= mreq inside the support
        if a.no_shift:
            req[:] = False
        dbl = G["foot_T"]["left"]["stance"] & G["foot_T"]["right"]["stance"]
        for r0, r1 in runs(dbl):  # a hold: both feet in stance for >= hold_min frames (not a step hand-over)
            if r1 - r0 + 1 < a.hold_min:
                dbl[r0:r1 + 1] = False
        mreq = np.where(dbl, a.com_margin, a.com_margin_step)  # per-frame static target (holds: com_margin)
        G["mreq"] = mreq
        margA = np.array([mm["margin"] for mm in measA])
        short = req & ~(margA >= mreq)
        if req.any():
            print(f"  CoM margin, feet and hands fixed (clip root), stoop frames with a stance foot and both feet down: "
                  f"{int(req.sum())} ({int((req & dbl).sum())} with both feet in stance: target {a.com_margin * 100:.1f} cm, "
                  f"else {a.com_margin_step * 100:.1f} cm), short: {int(short.sum())} (min {np.nanmin(margA[req]) * 100:.1f} cm)")
        u = np.zeros((T, 3))
        for r0, r1 in runs(zone):  # per stoop: mean inward normal of the support edge the CoM is beyond / closest to
            normals, wts = [], []
            for t in range(r0, r1 + 1):
                if short[t]:
                    h = ConvexHull(support_hull_pts(kin(qA[t])))
                    k = int(np.argmax(h.equations[:, :2] @ measA[t]["com"] + h.equations[:, 2]))
                    normals.append(-h.equations[k, :2])
                    wts.append(mreq[t] - margA[t])
            if not normals:
                continue
            n = np.average(np.array(normals), axis=0, weights=np.array(wts))
            n /= np.linalg.norm(n)
            u[r0:r1 + 1, :2] = n
            fx = np.mean([G["foot_T"][s]["R"][t][:2, 0] for s in SIDES for t in range(r0, r1 + 1) if G["foot_T"][s]["stance"][t]], 0)
            ang = np.degrees(np.arccos(np.clip(np.dot(n, -fx / np.linalg.norm(fx)), -1, 1)))
            print(f"  shift zone {r0}-{r1}: shift direction ({n[0]:+.3f}, {n[1]:+.3f}), {ang:.1f} deg from straight back")
        G["u"] = u
        G["qbase"] = qA
        if not a.no_shift and a.zmp_iters > 0:
            ZA = zmp_traj(qA, dt)[0]
            zmA = np.array([hull_margin(support_hull_pts(kin(qA[t])), ZA[t]) for t in range(T)])
            sst = single_stance()
            zmA_st = {t: hull_margin(stance_pts(qA[t], s_), ZA[t]) for t, s_ in sst.items()}
        smin, upmin, dzmin = np.zeros(T), np.zeros(T), np.zeros(T)
        movable = zone & np.any(u != 0, axis=1)
        for it in range(6):
            todo = [t for t in range(T) if req[t] and np.any(u[t] != 0)]
            vals = pmap(min_shift, todo)
            new = np.zeros(T)
            new[todo] = vals
            bad = [t for t, v in zip(todo, vals) if np.isnan(v)]
            if bad:
                print(f"  WARNING: no shift up to {a.max_shift * 100:.0f} cm reaches the margin in frames {bad}")
                new[bad] = a.max_shift
            smin = np.maximum(smin, new)
            # (with the ZMP stage this is only its starting point: the stage's QP bounds the acceleration and leaves
            # the clip's first frame free, where the hold target already needs a shift)
            G["s"] = envelope(smin, stoop & movable, a.shift_smooth, a.shift_ramp,
                              None if a.zmp_iters > 0 else a.shift_acc * dt**2)
            print(f"  pass {it}: backward root shift per-frame minimum max {smin.max() * 100:.2f} cm "
                  f"({int((smin > 0).sum())} frames > 0); schedule max {G['s'].max() * 100:.2f} cm, non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["s"] > 0)) or "none"))
            q2 = z_loop(np.array([r[0] for r in pmap(build_frame, range(T))]), upmin, dzmin)
            q3 = arm_stage(q2, "    arms (shifted root)")
            meas3, m3, tl3, kn3, z_short = static_state(q3)
            low_m = req & ~(m3 >= mreq)
            print(f"    CoM margin min {np.nanmin(m3[req]) * 100 if req.any() else np.nan:.2f} cm, frames short "
                  f"{int(low_m.sum())}" + (f" ({', '.join(f'f{t} {m3[t] * 100:.2f}/{mreq[t] * 100:.0f}' for t in np.flatnonzero(low_m))})"
                                           if low_m.any() else "") + f"; torso / thigh min {tl3.min() * 1000:.2f} mm, knee min {kn3.min():.2f} deg, "
                  f"frames short {z_short}")
            if not low_m.any() and not z_short:
                break
            G["qbase"] = q3  # the next pass bisects with these arms

        # dynamics: the static schedule's own accelerations (and the rises' / descents' dynamics) move the ZMP of a
        # perfect tracker by about (z_c / g) x the CoM acceleration; the schedule is re-solved with the ZMP linearised
        # around the current clip (Gauss-Newton passes; the legs, root lift / drop and arms rebuilt after each)
        if a.zmp_iters > 0 and movable.any():
            G["qbase"] = q3
            act = zone | (np.abs(Aop[:, zone]).sum(1) > 0)  # frames whose ZMP the schedule moves
            for zit in range(a.zmp_iters + 1):
                Zk, Vk, Ak, sup, zm, ds, zreq = zmp_state(q3)
                eqok = np.array([e is not None for _, e, _ in sup])
                rows = np.flatnonzero(act & eqok & ~np.isnan(zm))
                zm_st = {t: hull_margin(stance_pts(q3[t], s_), Zk[t]) for t, s_ in sst.items()}
                st_short = [t for t in sst if act[t] and zm_st[t] < min(a.zmp_margin, zmA_st[t] - 0.002) - 1e-4]
                zsh = np.union1d(rows[zm[rows] < zreq[rows] - 1e-4], st_short).astype(int)
                dsr = np.flatnonzero(zst & ds & eqok)
                low_m = req & ~(m3 >= mreq)
                zmp_log.append((outer, zit, int(len(zsh)), float(np.nanmin(zm[dsr])), float(G["s"].max())))
                print(f"  ZMP pass {zit}: SG21 ZMP short of its requirement in {len(zsh)} frames"
                      + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(np.isin(np.arange(T), zsh)))}; worst "
                         f"{(zreq[zsh] - zm[zsh]).max() * 100:.2f} cm)" if len(zsh) else "")
                      + f"; stoop double-support min {np.nanmin(zm[dsr]) * 100:.2f} cm; static CoM short in "
                      f"{int(low_m.sum())}; shift max {G['s'].max() * 100:.2f} cm")
                if (not len(zsh) and not low_m.any() and not z_short) or zit == a.zmp_iters:
                    break
                if low_m.any():  # the root lift / drop moved: per-frame static minimum raised where it fell short
                    todo = list(np.flatnonzero(low_m))
                    vals = pmap(min_shift, todo)
                    smin[todo] = np.maximum(smin[todo], np.nan_to_num(np.array(vals), nan=a.max_shift))
                G["Qk"], G["Vk"], G["Ak"] = q3, Vk, Ak
                jac = pmap(zmp_jac, list(rows))
                lin = [(t, sup[t][1][:, :2], sup[t][1][:, 2], Zk[t], P, Az) for t, (P, Az) in zip(rows, jac)]
                jd = dict(zip(rows, jac))
                for t, s_ in sst.items():  # single stance: the stance foot alone, no worse than without the shift
                    if t not in jd:
                        continue
                    h_ = ConvexHull(stance_pts(q3[t], s_))
                    lin.append((t, h_.equations[:, :2], h_.equations[:, 2], Zk[t], jd[t][0], jd[t][1],
                                min(a.zmp_margin, zmA_st[t] - 0.002) + a.zmp_tol))
                s_prev = G["s"].copy()
                G["s"], slack = zmp_schedule(G["s"], smin, movable, lin, zreq + a.zmp_tol, Aop, dt, G["opts"])
                zmp_hist.append(dict(outer=outer, it=zit, s_prev=s_prev, s=G["s"].copy(), smin=smin.copy(), zm=zm.copy(),
                                     zreq=zreq.copy(), slack=slack.copy()))
                print(f"    schedule QP: shift max {G['s'].max() * 100:.2f} cm, non-zero in "
                      + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["s"] > 0)) or "none")
                      + f"; acceleration max {np.abs(np.diff(G['s'], 2)).max() / dt**2:.2f} m/s2; linearised ZMP slack in "
                      f"{int((slack > 1e-5).sum())} frames"
                      + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(slack > 1e-5))}, max {slack.max() * 100:.2f} cm)"
                         if (slack > 1e-5).any() else ""))
                q2 = z_loop(np.array([r[0] for r in pmap(build_frame, range(T))]), upmin, dzmin)
                q3 = arm_stage(q2, "    arms (shifted root)")
                meas3, m3, tl3, kn3, z_short = static_state(q3)
                G["qbase"] = q3
        if outer == 2 or not refine_pins(q2, "pins (shifted root)"):
            break
        rebuild_targets()
        G["s"], G["u"], G["up"], G["dz"] = np.zeros(T), np.zeros((T, 3)), np.zeros(T), np.zeros(T)
        q1 = swing_push()

    zcheck = (not a.no_shift) and a.zmp_iters > 0
    act = zone | (np.abs(Aop[:, zone]).sum(1) > 0)  # frames whose ZMP the shift schedule moves

    # ---- 6. joint accelerations over the clip's own per-joint maximum: joint-space clean-up where the joint is free
    #         (leg joints outside their foot's stance phases, arm joints anywhere); kept only if the floor / clearance
    #         checks still hold ----
    if a.acc_clean:
        free = np.ones((T, len(names)), bool)
        for s in SIDES:
            for c in G["leg_cols"][s]:
                free[:, c - 7] = ~G["foot_T"][s]["stance"]
        cols_all = [G["leg_cols"][s][i] for s in SIDES for i in range(6)] + [c for s in SIDES for c in G["arm_cols"][s]]
        jsel = [c - 7 for c in cols_all]
        newj, wins = limit_joint_acc(q3[:, 7:][:, jsel], q0[:, 7:][:, jsel], free[:, jsel], dt)
        meas0_ = pmap(measure_frame, list(q0))

        def bad_frames(mm_list, qq):
            bad = np.zeros(T, bool)
            for t, (mm, m0_) in enumerate(zip(mm_list, meas0_)):
                bad[t] = (min(mm[f"{s}_low"] for s in SIDES) < -5e-5 or mm["hand_z"] < a.hand_clearance
                          or (mm["self_arm"] < 0.003 and mm["self_arm"] < m0_["self_arm"] - 1e-9)
                          or (mm["self_leg"] < 0.003 and mm["self_leg"] < m0_["self_leg"] - 1e-9)
                          or (req[t] and not mm["margin"] >= mreq[t])
                          or mm["load"] > m0_["load"] + 1e-6 or mm["self_trunk"] < G["trunk_req"][t] - 1e-9
                          or min(mm[f"{s}_knee"] for s in SIDES) < a.knee_ok - 1e-9)
            if zcheck:  # the dynamic ZMP where the shift acts
                zm_, zreq_ = zmp_state(qq)[4:7:2]
                bad |= act & ~np.isnan(zm_) & (zm_ < zreq_ - 1e-4)
            return bad
        bad3 = bad_frames(meas3, q3)  # frames already failing before the clean-up are not held against it
        keep = list(wins)
        for _ in range(4):  # windows whose frames would break a check are dropped (joint back to the clean-up input)
            qc = q3.copy()
            for j, wa, wb in keep:
                qc[wa:wb + 1, cols_all[j]] = newj[wa:wb + 1, j]
            measC = pmap(measure_frame, list(qc))
            bad = bad_frames(measC, qc) & ~bad3
            drop = [w for w in keep if bad[max(w[1] - 1, 0):w[2] + 2].any()]
            if not drop:
                break
            keep = [w for w in keep if w not in drop]
        # arm windows dropped above: the smoothing again with the forearm clearance, the arm floor and the waist load
        # linearised as constraints (re-linearised until the exact checks hold), kept if no check breaks
        armc = {c for s_ in SIDES for c in G["arm_cols"][s_]}
        bound_all = np.abs(np.diff(q0[:, 7:], 2, axis=0)).max(0) * (1 + 1e-9)
        load_max = np.array([mm["load"] for mm in meas0_]) + 1e-6
        rescued = []
        arm_extra = []  # (frames a..b, arm columns, values) of the redone windows
        for j, wa, wb in [w for w in wins if w not in keep and cols_all[w[0]] in armc]:
            qb = q3.copy()
            for jj, xa, xb in keep:
                qb[xa:xb + 1, cols_all[jj]] = newj[xa:xb + 1, jj]
            for xa, xb, cs_, xv in arm_extra:
                qb[xa:xb + 1, cs_] = xv
            side = next(s_ for s_ in SIDES if cols_all[j] in G["arm_cols"][s_])
            cs = G["arm_cols"][side]
            x = arm_window_qp(qb, cs, wa, wb, [bound_all[c - 7] for c in cs], (0.003, a.hand_clearance, load_max))
            if x is None:
                continue
            qb[wa:wb + 1, cs] = x
            measB = pmap(measure_frame, list(qb))
            if not (bad_frames(measB, qb) & ~bad3).any():
                arm_extra.append((wa, wb, cs, x))
                rescued.append((j, wa, wb))
        if rescued:
            qc = q3.copy()
            for j, wa, wb in keep:
                qc[wa:wb + 1, cols_all[j]] = newj[wa:wb + 1, j]
            for wa, wb, cs, xv in arm_extra:
                qc[wa:wb + 1, cs] = xv
            measC = pmap(measure_frame, list(qc))
            bad = bad_frames(measC, qc) & ~bad3
            print("  acceleration clean-up, arm windows redone (that arm's shoulder pitch / roll and elbow together, the "
                  "clearance / floor / load linearised): " + ", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" for j, wa, wb in rescued))
        print(f"  acceleration clean-up: kept {len(keep)} of {len(wins)} joint windows ("
              + ", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" for j, wa, wb in keep) + "); dropped (a check would fail): "
              + (", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" for j, wa, wb in wins
                           if (j, wa, wb) not in keep and (j, wa, wb) not in rescued) or "none"))
        if (keep or rescued) and not bad.any():
            q3, meas3 = qc, measC

    # ---- 7. write the clip (converter conventions) ----
    mc = mujoco.MjModel.from_xml_path(str(repo / CONV_MJCF))
    assert [mc.joint(i).name for i in range(1, mc.njnt)] == names
    q = q3.copy()
    same = np.abs(q - q0) < 1e-13
    q[same] = q0[same]  # exact copies where nothing changed
    qvel = src["joint_vel"] + (converter_qvel(q, dt) - converter_qvel(q0, dt))
    old = forward_kinematics(mc, q0, src["joint_vel"])
    new = forward_kinematics(mc, q, qvel)
    for k in ("body_pos_w", "body_quat_w"):
        assert np.abs(old[k] - src[k]).max() < 1e-9, f"{k}: the conversion model does not reproduce the clip"
    out = dict(src)
    out["joint_pos"], out["joint_vel"] = q, qvel
    for k in BODY_KEYS:
        out[k] = src[k] + (new[k] - old[k])
    changed = np.any(q != q0, axis=1)
    hit = np.zeros(T + 2, bool)
    hit[np.flatnonzero(changed) + 1] = True
    touched = hit[:-2] | hit[1:-1] | hit[2:]
    touched[0] |= touched[1]
    touched[-1] |= touched[-2]
    for k in ("joint_pos", "joint_vel", *BODY_KEYS):
        badf = np.flatnonzero(np.any((out[k] != src[k]).reshape(T, -1), axis=1) & ~touched)
        assert not len(badf), f"{k} changed outside the edit, frames {badf}"
    np.savez(a.out, **out)
    if a.schedule_out:
        np.savez(a.schedule_out, s=G["s"], s_min=smin, u=u, dz=G["dz"], dz_min=dzmin, up=G["up"], up_min=upmin,
                 trunk_req=G["trunk_req"], tau0=G["tau0"], req=req, root_shift=q[:, :3] - q0[:, :3],
                 **{f"lift_{s}": G["lift"][s] for s in SIDES}, **{f"push_{s}": G["push"][s] for s in SIDES},
                 **{f"stance_{s}": G["foot_T"][s]["stance"] for s in SIDES}, **{f"w_{s}": G["foot_T"][s]["w"] for s in SIDES},
                 **{f"pin_off_{s}": np.array(G["pin_off"][s]) for s in SIDES},
                 **{f"arm_floor_{s}": G["arm_floor"][s] for s in SIDES}, margin_feet_hands=margA, q_feet=q1, q_feet_arms=qA,
                 zmp_slack=slack, zmp_clip_margin=zm0, zmp_noshift_margin=np.full(T, np.nan) if zmA is None else zmA,
                 zone=zone, zmp_stoop=zst, mreq=mreq,
                 zmp_hist_s=np.array([h["s"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_zm=np.array([h["zm"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_zreq=np.array([h["zreq"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_slack=np.array([h["slack"] for h in zmp_hist]).reshape(-1, T))

    # ---- 8. summary and self-check ----
    get = lambda lst, k: np.array([x[k] for x in lst])  # noqa: E731
    meas0 = pmap(measure_frame, list(q0))
    print(f"[feet] changed frames {int(changed.sum())} of {T}; bit-identical (incl. velocities) {int((~touched).sum())}")
    checks = {}
    worst_low, worst_tilt, worst_drift, worst_yaw = 0.0, 0.0, 0.0, 0.0
    tilt_over = []
    lows = np.stack([get(meas3, f"{s}_low") for s in SIDES], 1)
    for s in SIDES:
        st = G["foot_T"][s]["stance"]
        low = get(meas3, f"{s}_low")
        tl = get(meas3, f"{s}_tilt")
        worst_low = max(worst_low, np.abs(low[st]).max())
        worst_tilt = max(worst_tilt, np.abs(tl[st]).max())
        tilt_over += [(s, t, tl[t]) for t in np.flatnonzero(st) if np.abs(tl[t]).max() > 1.0]
        cc = get(meas3, f"{s}_c")
        yy = get(meas3, f"{s}_yaw")
        for k, (p0, p1) in enumerate(G["phase_runs"][s]):
            sl = slice(p0, p1 + 1)
            pk, Rk = pin_pose(s, k, *G["pin_off"][s][k])
            cxy, yk = (pk + Rk @ G["cl"])[:2], np.arctan2(Rk[1, 0], Rk[0, 0])
            worst_drift = max(worst_drift, np.linalg.norm(cc[sl, :2] - cxy, axis=1).max())
            dy = (yy[sl] - yk + np.pi) % (2 * np.pi) - np.pi
            worst_yaw = max(worst_yaw, np.degrees(np.abs(dy)).max())
    checks["stance soles on the floor (lowest point |z| <= 1 mm)"] = worst_low <= 0.001
    checks["no sole below the floor (any frame, 0.05 mm numerical tolerance)"] = lows.min() >= -5e-5
    checks["stance feet pinned (xy <= 1 mm, yaw <= 0.1 deg)"] = worst_drift <= 0.001 and worst_yaw <= 0.1
    print(f"  stance feet: lowest point |z| max {worst_low * 1000:.4f} mm, sole tilt max {worst_tilt:.2f} deg "
          f"({len(tilt_over)} stance foot-frames over 1 deg), pin drift max {worst_drift * 1000:.4f} mm / {worst_yaw:.4f} deg;"
          f" deepest sole point anywhere {lows.min() * 1000:.4f} mm")
    if tilt_over:
        print("    stance frames with the sole tilted > 1 deg (pitch/roll, limit-bound): "
              + ", ".join(f"{s[0]}{t} ({p:+.1f}/{r:+.1f})" for s, t, (p, r) in tilt_over))
    m3 = get(meas3, "margin")
    if req.any():
        checks[f"static CoM >= {a.com_margin * 100:.0f} cm inside the support (stoop frames, both feet in stance; "
               f"{a.com_margin_step * 100:.0f} cm with one foot in stance and both down)"] = bool(np.all(m3[req] >= mreq[req] - 1e-9))
        for lab, msk in (("both feet in stance", req & dbl), ("one foot in stance", req & ~dbl)):
            if msk.any():
                print(f"  static CoM margin, stoop frames, {lab} ({int(msk.sum())}): min "
                      f"{np.nanmin(get(meas0, 'margin')[msk]) * 100:.1f} -> {np.nanmin(m3[msk]) * 100:.2f} cm")
    # dynamic ZMP of a perfect tracker (SG21 inverse dynamics) in the 1-cm support
    Zf, _, _, supf, zmf, dsf, zreqf = zmp_state(q)
    dsr = zst & dsf & ~np.isnan(zmf)
    both_ok = ~np.isnan(zmf) & ~np.isnan(zm0)
    worse = both_ok & (zmf < zm0 - a.zmp_worse)
    worse_out = both_ok & (zmf < np.minimum(a.zmp_margin, zm0 - a.zmp_worse) - 1e-4)
    print(f"  SG21 ZMP in the 1-cm support, stoop double-support frames ({int(dsr.sum())}): min "
          f"{np.nanmin(zm0[dsr]) * 100:.2f} -> {np.nanmin(zmf[dsr]) * 100:.2f} cm, below {a.zmp_margin * 100:.1f} cm in "
          f"{int((zm0[dsr] < a.zmp_margin).sum())} -> {int((zmf[dsr] < a.zmp_margin - 1e-4).sum())} frames"
          + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(dsr & (zmf < a.zmp_margin - 1e-4)))})"
             if (dsr & (zmf < a.zmp_margin - 1e-4)).any() else ""))
    print(f"  SG21 ZMP vs the clip: more than {a.zmp_worse * 1000:.0f} mm worse in {int(worse.sum())} frames, of them below "
          f"min({a.zmp_margin * 100:.1f} cm, clip - {a.zmp_worse * 1000:.0f} mm) in {int(worse_out.sum())}"
          + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(worse_out))})" if worse_out.any() else ""))
    if zcheck:
        by_shift = worse_out & act & ~dsr & ~np.isnan(zmA) & (zmf < zmA - 0.002 - 1e-4)
        by_feet = worse_out & ~by_shift & ~dsr
        if by_feet.any():
            print(f"    of them outside the stoop double-support frames with the fixed feet alone (no shift) already that "
                  f"low: {', '.join(f'{r0}-{r1}' for r0, r1 in runs(by_feet))} (no-shift clip "
                  + ", ".join(f"f{t} {zmA[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm; this clip "
                  + ", ".join(f"f{t} {zmf[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm; clip "
                  + ", ".join(f"f{t} {zm0[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm)")
        sstf = single_stance()
        st_bad = [t for t, s_ in sstf.items() if act[t] and hull_margin(stance_pts(q[t], s_), Zf[t])
                  < min(a.zmp_margin, zmA_st[t] - 0.002) - 1e-4]
        print(f"  SG21 ZMP vs the stance foot alone in the {len(sstf)} single-stance frames (the other foot in swing): "
              f"pushed out by the shift (below min({a.zmp_margin * 100:.1f} cm, no-shift clip - 2 mm)) in {len(st_bad)}"
              + (f" ({', '.join(f'f{t}' for t in st_bad)})" if st_bad else ""))
        checks["SG21 ZMP in single stance: the shift pushes it no further out of the stance foot (2 mm)"] = not st_bad
        checks[f"SG21 ZMP >= {a.zmp_margin * 100:.1f} cm inside the 1-cm support (stoop double-support frames)"] = bool(
            np.all(zmf[dsr] >= a.zmp_margin - 1e-4))
        checks[f"SG21 ZMP elsewhere no worse than min({a.zmp_margin * 100:.1f} cm, clip - {a.zmp_worse * 1000:.0f} mm), or "
               f"than the fixed feet without the shift - 2 mm"] = bool(not by_shift.any())
    hz = get(meas3, "hand_z")
    checks[f"arm geoms >= {a.hand_clearance * 100:.1f} cm above the floor"] = hz.min() >= a.hand_clearance
    sa, sl_, st_ = get(meas3, "self_arm"), get(meas3, "self_leg"), get(meas3, "self_trunk")
    sa0, sl0, st0 = get(meas0, "self_arm"), get(meas0, "self_leg"), get(meas0, "self_trunk")
    checks[f"forearm >= 3 mm, leg-leg >= 3 mm (or >= the clip's), torso-thigh (training capsules) >= "
           f"{a.trunk_min * 1000:.0f} mm and >= min({a.trunk_keep * 1000:.0f} mm, clip's)"] = bool(
        np.all((sa >= 0.003) | (sa >= sa0 - 1e-9)) and np.all((sl_ >= 0.003) | (sl_ >= sl0 - 1e-9))
        and np.all(st_ >= G["trunk_req"] - 1e-9))
    print(f"  lowest arm geom min {get(meas0, 'hand_z').min() * 100:.1f} -> {hz.min() * 100:.2f} cm; min distance forearm "
          f"{sa0.min() * 1000:.1f} -> {sa.min() * 1000:.1f} mm, leg-leg {sl0.min() * 1000:.1f} -> {sl_.min() * 1000:.1f} mm, "
          f"torso-thigh (training capsules) {st0.min() * 1000:.2f} (f{int(np.argmin(st0))}, {int((st0 < 0).sum())} frames < 0) -> "
          f"{st_.min() * 1000:.2f} mm (f{int(np.argmin(st_))}, {int((st_ < 0).sum())} frames < 0)")
    ld, ld0 = get(meas3, "load"), get(meas0, "load")
    checks["static waist-pitch load <= the clip's in every frame"] = bool(np.all(ld <= ld0 + 1e-6))
    print(f"  static waist-pitch load vs the clip per frame: higher in {int((ld > ld0 + 1e-6).sum())} frames (max "
          f"{(ld - ld0).max():+.4f} Nm), lower in {int((ld < ld0 - 1e-6).sum())} (by up to {(ld0 - ld).max():.2f} Nm); max "
          f"{ld0.max():.2f} -> {ld.max():.2f} Nm")
    kn = np.stack([get(meas3, f"{s}_knee") for s in SIDES], 1)
    kn0 = np.stack([get(meas0, f"{s}_knee") for s in SIDES], 1)
    checks[f"knee >= {a.knee_ok:.0f} deg (clip min {kn0.min():.1f})"] = bool(kn.min() >= a.knee_ok - 1e-9)
    print(f"  knee min left / right {kn0[:, 0].min():.2f} / {kn0[:, 1].min():.2f} -> {kn[:, 0].min():.2f} / "
          f"{kn[:, 1].min():.2f} deg; root lift max {G['up'].max() * 1000:.1f} mm, drop max {G['dz'].max() * 1000:.1f} mm")
    for s in SIDES:  # heel-offs: the heel rises monotonically over each ramp out where the clip's does
        heel, heel0 = get(meas3, f"{s}_heel"), get(meas0, f"{s}_heel")
        for k, (p0, p1) in enumerate(G["phase_runs"][s]):
            fr = [t for t in range(p1 + 1, T) if G["foot_T"][s]["idx"][t] == k]
            if len(fr) < 2:
                continue
            dh = np.diff(heel[fr])
            print(f"    {s} heel-off after {p0}-{p1} (f{fr[0]}-{fr[-1]}): heel {heel[fr[0]] * 1000:.1f} -> {heel[fr[-1]] * 1000:.1f}"
                  f" mm, largest drop between frames {max(0.0, -dh.min()) * 1000:.2f} mm (clip "
                  f"{max(0.0, -np.diff(heel0[fr]).min()) * 1000:.2f} mm)")
    m = G["m"]
    jr = np.array([m.jnt_range[m.joint(n).id] for n in names])
    hard = ((q[:, 7:] < jr[:, 0] - 1e-6) | (q[:, 7:] > jr[:, 1] + 1e-6)) & (np.abs(q[:, 7:] - q0[:, 7:]) > 0)
    vlim = {}
    for j in ET.parse(repo / URDF).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity"):
            vlim[j.get("name")] = float(lim.get("velocity"))
    vl = np.array([vlim[n] for n in names])
    share = (np.abs(np.diff(q[:, 7:], axis=0)) / dt / vl).max(0)
    share0 = (np.abs(np.diff(q0[:, 7:], axis=0)) / dt / vl).max(0)
    checks["joint limits, speed <= 0.9 x URDF (or <= the clip's)"] = bool(
        not hard.any() and np.all((share <= 0.9 + 1e-9) | (share <= share0 + 1e-9)))
    acc = np.abs(np.diff(q[:, 7:], 2, axis=0)).max(0) / dt**2
    acc0 = np.abs(np.diff(q0[:, 7:], 2, axis=0)).max(0) / dt**2
    racc = np.abs(np.diff(q[:, :3], 2, axis=0)).max(0) / dt**2
    racc0 = np.abs(np.diff(q0[:, :3], 2, axis=0)).max(0) / dt**2
    over = np.flatnonzero(acc > acc0 + 1e-9)
    legs_ = [c - 7 for s in SIDES for c in G["leg_cols"][s]]
    arms_ = [c - 7 for s in SIDES for c in G["arm_cols"][s]]
    checks["joint accelerations <= the clip's own maximum for that joint, root acceleration <= the clip's"] = bool(
        len(over) == 0 and np.all(racc <= racc0 + 1e-9))
    acc_t = np.abs(np.diff(q[:, 7:], 2, axis=0)) / dt**2
    print(f"  joint speed share max {share.max():.2f} (clip {share0.max():.2f}); largest leg / arm joint acceleration "
          f"{acc[legs_].max():.0f} / {acc[arms_].max():.0f} rad/s2 (clip {acc0[legs_].max():.0f} / {acc0[arms_].max():.0f}); "
          f"root acc xyz max {np.round(racc, 1)} (clip {np.round(racc0, 1)}) m/s2")
    print("  joints whose frame-to-frame acceleration exceeds the clip's own max for that joint: "
          + (", ".join(f"{names[j]} {acc[j]:.0f}/{acc0[j]:.0f} (+{100 * (acc[j] / acc0[j] - 1):.0f} %, frames "
                       f"{', '.join(str(int(t) + 1) for t in np.flatnonzero(acc_t[:, j] > acc0[j] + 1e-9))})" for j in over)
             or "none"))
    dq = np.degrees(np.abs(q[:, 7:] - q0[:, 7:]))
    print("  largest joint changes (deg): " + ", ".join(f"{names[j]} {dq[:, j].max():.1f}" for j in np.argsort(-dq.max(0))[:10]))
    sh = q[:, :3] - q0[:, :3]
    print(f"  root shift max {np.linalg.norm(sh, axis=1).max() * 100:.2f} cm (down {max(0, -sh[:, 2].min()) * 100:.2f}); "
          f"static waist load max {get(meas0, 'load').max():.2f} -> {get(meas3, 'load').max():.2f} Nm; trunk lean max "
          f"{get(meas0, 'lean').max():.2f} -> {get(meas3, 'lean').max():.2f} deg; torso world orientation change max "
          f"{max(np.degrees(Rot.from_matrix(kin(q0[t]).xmat[m.body('torso_link').id].reshape(3, 3).T @ kin(q[t]).xmat[m.body('torso_link').id].reshape(3, 3)).magnitude()) for t in range(T)):.2e} deg")
    print("  self-check: " + "; ".join(f"{k} {'OK' if v else 'FAIL'}" for k, v in checks.items()))
    print(f"[feet] wrote {a.out} ({time.time() - t_start:.0f} s)")
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
