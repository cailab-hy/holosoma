#!/usr/bin/env python3
"""Per-clip adjustment of the X2 kick2 reference, second kick (right foot): a kick the robot can stand under.

What the retarget asks for in the second kick (clip frames ~204-248) and what the teachers did with it
(validation/results/x2_reference_rules/landing_check):
  * the stance (left) foot turns 65-70 deg and slides 20-24 cm on the floor while it is the only support (a human
    skips on the ball of the foot); the teachers hop instead (stance foot unloaded in 74 % of the rollouts at frame 216);
  * the pelvis is tilted up to 54 deg with the stance hip pitch at -97 deg; the teachers stay at 35 deg / -61 deg,
    open the kicking hip twice as far, kick 10-13 cm higher than the reference and drop the foot 12 frames early;
  * the centre of mass sits on the edge of the stance sole during the kick and 3-5 cm outside it in the last 10 cm of
    the descent, so the slow flat landing of the common rules cannot be followed.

The edit (before apply_reference_rules.py, which then pins the stance foot flat and shapes the landing):
  1 Stance foot planted, kick in place. The left foot stays where its small step before the kick lands (--stance-land:
    median sole position of the source there; heading of its stance phase after the kick, --stance-next), flat, from
    that landing to the end of --stance-next. The source travels on from there (pelvis 30 cm, stance foot 20 cm, of
    which 11 cm are left after the kick); that travel is taken out: every frame after the kick is the source moved by
    one constant horizontal vector (pin - the source's sole position in --stance-next), joints untouched.
  2 Pelvis tilt. The tilt of the pelvis from vertical is scaled in the kick (--tilt-window: ramp in, core, ramp out) so
    that its peak is --tilt-peak deg; the tilt direction and the heading are kept, the pelvis origin is the pivot.
  3 Centre of mass over the stance sole. While the kicking foot is in the air (--kick: lift-off, touchdown) the pelvis
    is moved horizontally by the smallest amount that puts the static centre of mass --com-margin inside the hull of
    the planted sole; the shift comes in from the start of the pre-step and goes over to the constant vector of 1 in
    --shift-out frames after the touchdown (C2 ramps, light smoothing). The kicking foot moves with the pelvis while it
    is in the air and keeps the source's foot height and hip-to-ankle distance (the leg is as straight as in the
    source although the pelvis is more upright); over the last --land-blend frames before the touchdown it goes over
    to the constant vector, so it lands where the source lands relative to the stance foot.
  Both legs are re-solved by inverse kinematics for their foot poses (bounded least squares, joint limits, knee >= 10
  deg) in the frames from the pre-step to the end of the transition; the arms and the waist are untouched.

Velocities and body arrays are rewritten with the converter conventions, as apply_reference_rules.py does.

usage (retargeting python, repo root):
  python -B build_kick2_posture.py IN.npz OUT.npz [--tilt-peak 35] [--com-margin 0.025] [--report OUT.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "scripts"))
from limit_wbt_motion_joint_velocity import BODY_KEYS, forward_kinematics  # noqa: E402

CONV_MJCF = "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml"
TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_CYL = [(0.0375, -0.045, 0.135), (0.038, -0.03, 0.174), (0.038, -0.015, 0.184), (0.038, 0.0, 0.188),
        (0.038, 0.015, 0.184), (0.038, 0.03, 0.174), (0.0375, 0.045, 0.135)]
SOLE = np.array([(x0 + s * L / 2, y, -0.0732) for x0, y, L in _CYL for s in (-1, 1)] + [(0.0, 0.0, -0.0732)])


def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def ramp(t, a, b):
    """0 at frame a, 1 at frame b, C2."""
    return smootherstep((np.asarray(t, float) - a) / float(b - a))


def converter_qvel(qpos, dt):
    """Root and joint velocities as convert_data_format_mj.py computes them (as fix_feet_com.converter_qvel)."""
    lin = np.gradient(qpos[:, :3], dt, axis=0)
    r = Rot.from_quat(qpos[:, [4, 5, 6, 3]])
    omega = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * dt)
    omega = np.concatenate([omega[:1], omega, omega[-1:]], 0)
    return np.concatenate([lin, omega, np.gradient(qpos[:, 7:], dt, axis=0)], 1)


def inset_project(p, verts, margin, iters=200):
    """Nearest point to p (2-D) inside the convex polygon verts (counter-clockwise) shrunk by margin (Dykstra-free
    alternating projection; the shrunk polygon is not empty for the sole and the margins used here)."""
    p = p.copy()
    n = len(verts)
    for _ in range(iters):
        worst = 0.0
        for i in range(n):
            a, b = verts[i], verts[(i + 1) % n]
            e = b - a
            nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)  # inward for a counter-clockwise polygon
            viol = margin - (p - a) @ nrm
            if viol > 0:
                p = p + viol * nrm
                worst = max(worst, viol)
        if worst < 1e-7:
            break
    return p


def hull_margin(p, verts):
    best = np.inf
    for i in range(len(verts)):
        a, b = verts[i], verts[(i + 1) % len(verts)]
        e = b - a
        best = min(best, (p - a) @ (np.array([-e[1], e[0]]) / np.linalg.norm(e)))
    return best


class Robot:
    def __init__(self, names):
        self.m = mujoco.MjModel.from_xml_path(str(REPO / TRAIN_MJCF))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        self.names = names
        self.col = {s: [7 + names.index(f"{s}_{j}_joint") for j in LEG] for s in ("left", "right")}
        self.body = {s: m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        self.rng = {}
        for s in ("left", "right"):
            r = np.array([m.jnt_range[m.joint(f"{s}_{j}_joint").id] for j in LEG])
            r[3, 0] = max(r[3, 0], np.radians(10.0))  # knee kept bent at least 10 deg, as the rules' leg solve
            self.rng[s] = r
        self.pelvis = m.body("pelvis").id

    def set(self, q):
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[:7] = q[:7]
        d.qpos[self.adr] = q[7:]
        mujoco.mj_kinematics(self.m, d)

    def foot(self, q, s):
        self.set(q)
        return self.d.xpos[self.body[s]].copy(), self.d.xmat[self.body[s]].reshape(3, 3).copy()

    def com(self, q):
        self.set(q)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.subtree_com[self.pelvis].copy()

    def leg_ik(self, q, s, tpos, tR, x0, reg=0.003, wrot=0.1):
        """Bounded least squares on the ankle's 6-D pose error (m; rad x wrot m), tied weakly to x0 (reg m per rad)."""
        cols, body = self.col[s], self.body[s]
        lo, hi = self.rng[s][:, 0], self.rng[s][:, 1]
        xs = np.clip(x0, lo + 1e-9, hi - 1e-9)
        d, m = self.d, self.m

        def res(x):
            q[cols] = x
            d.qpos[:7] = q[:7]
            d.qpos[self.adr] = q[7:]
            mujoco.mj_kinematics(m, d)
            return np.r_[d.xpos[body] - tpos, wrot * Rot.from_matrix(d.xmat[body].reshape(3, 3) @ tR.T).as_rotvec(), reg * (x - xs)]

        d.qpos[:] = m.qpos0
        sol = least_squares(res, xs, bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
        q[cols] = sol.x
        r = res(sol.x)
        return float(np.linalg.norm(r[:3])), float(np.linalg.norm(r[3:6]) / wrot)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motion")
    ap.add_argument("out")
    ap.add_argument("--tilt-peak", type=float, default=35.0, help="largest pelvis tilt in the kick after the edit (deg)")
    ap.add_argument("--tilt-window", type=int, nargs=4, default=[200, 212, 240, 252], help="ramp in from, core from, core to, ramp out to")
    ap.add_argument("--com-margin", type=float, default=0.025, help="static CoM this far inside the stance sole hull (m)")
    ap.add_argument("--pre-step", type=int, nargs=2, default=[188, 198], help="left foot: lift-off and landing of the step before the kick")
    ap.add_argument("--stance-land", type=int, nargs=2, default=[200, 204], help="left foot at rest after the pre-step: the pin position")
    ap.add_argument("--stance-next", type=int, nargs=2, default=[255, 271], help="left stance phase after the kick: pin heading, travel vector")
    ap.add_argument("--kick", type=int, nargs=2, default=[203, 248], help="right foot: last frame on the floor, first frame back on it")
    ap.add_argument("--shift-out", type=int, default=16, help="frames after the touchdown over which the pelvis shift goes to the travel vector")
    ap.add_argument("--land-blend", type=int, default=12, help="frames before the touchdown over which the kicking foot goes to its landing place")
    ap.add_argument("--foot-gap", type=float, default=0.01, help="smallest gap between the planted sole and the right sole before the kick (m)")
    ap.add_argument("--smooth", type=float, default=2.0, help="Gaussian sigma of the pelvis-shift schedule (frames)")
    ap.add_argument("--clearance", type=float, nargs=2, default=[0.01, 0.12], help="kick foot follows the pelvis shift between these clearances (m)")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)

    with np.load(a.motion, allow_pickle=False) as f:
        src = {k: np.array(f[k]) for k in f.files}
    names = [str(n) for n in src["joint_names"]]
    q0 = src["joint_pos"].astype(float)
    T = len(q0)
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])
    rb = Robot(names)
    fr = np.arange(T)

    # ---- source foot poses, sole heights ----
    S = {s: [rb.foot(q0[t], s) for t in range(T)] for s in ("left", "right")}
    low = {s: np.array([(p + SOLE @ R.T)[:, 2].min() for p, R in S[s]]) for s in S}
    floor = min(np.quantile(low[s], 0.2) for s in S)
    yaw = {s: np.unwrap(np.array([np.arctan2(R[1, 0], R[0, 0]) for _, R in S[s]])) for s in S}
    l0, l1 = a.pre_step
    a0, a1 = a.stance_land
    p0, p1 = a.stance_next
    k0, k1 = a.kick
    tail = max(p0 + 8, k1 + a.shift_out + int(np.ceil(3 * a.smooth)))  # from here on: the source moved by the travel vector
    e0, e1 = l0, tail

    # ---- 1. planted stance foot, travel vector ----
    def sole_xy(pos, R):
        return pos[:2] + SOLE[:, :2] @ R[:2, :2].T

    def poly_gap(P, Q):
        """Smallest distance between two convex polygons (vertex-edge distances; -1 if a vertex is inside the other)."""
        best = np.inf
        for A, B in ((P, Q), (Q, P)):
            H = B[ConvexHull(B).vertices]
            for v in A:
                if hull_margin(v, H) > 0:
                    return -1.0
                for i in range(len(H)):
                    u, w = H[i], H[(i + 1) % len(H)]
                    tt = np.clip((v - u) @ (w - u) / ((w - u) @ (w - u)), 0, 1)
                    best = min(best, np.linalg.norm(v - (u + tt * (w - u))))
        return float(best)

    next_xy = np.median([S["left"][t][0][:2] for t in range(p0, p1 + 1)], axis=0)
    pin_yaw = float(np.median(yaw["left"][p0:p1 + 1]))
    Rpin = Rot.from_euler("z", pin_yaw).as_matrix()
    pin_xy = np.median([S["left"][t][0][:2] for t in range(a0, a1 + 1)], axis=0)
    pin_z = float(-SOLE[0, 2])  # flat sole on z = 0
    r_c = np.mean([S["right"][t][0][:2] for t in range(l1, k0 + 1)], axis=0)
    away = (pin_xy - r_c) / np.linalg.norm(pin_xy - r_c)
    nudge = 0.0
    gap = lambda xy: min(poly_gap(xy + SOLE[:, :2] @ Rpin[:2, :2].T, sole_xy(*S["right"][t])) for t in range(l1, k0 + 1))  # noqa: E731
    gap0 = gap(pin_xy)
    while gap(pin_xy + nudge * away) < a.foot_gap and nudge < 0.08:
        nudge += 0.002
    pin_xy = pin_xy + nudge * away
    travel = pin_xy - next_xy
    TL = [(p.copy(), R.copy()) for p, R in S["left"]]
    d_xy, d_yaw = pin_xy - S["left"][l1][0][:2], pin_yaw - yaw["left"][l1]
    for t in range(l0, l1 + 1):  # the pre-step is carried to the pin
        w = float(ramp(t, l0, l1))
        p, R = S["left"][t]
        TL[t] = (np.r_[p[:2] + w * d_xy, p[2]], Rot.from_euler("z", w * d_yaw).as_matrix() @ R)
    land = TL[l1]
    for t in range(l1 + 1, p0 + 1):  # settle flat on the pin, then stay
        w = float(ramp(t, l1, l1 + 4))
        Rt = (Rot.from_matrix(land[1]) * Rot.from_rotvec(w * (Rot.from_matrix(land[1]).inv() * Rot.from_matrix(Rpin)).as_rotvec())).as_matrix()
        TL[t] = (np.r_[pin_xy, (1 - w) * land[0][2] + w * pin_z], Rt)
    for t in range(p0 + 1, T):  # over to the source moved by the travel vector
        w = float(ramp(t, p0, p0 + 8))
        p, R = S["left"][t]
        Rt = (Rot.from_matrix(Rpin) * Rot.from_rotvec(w * (Rot.from_matrix(Rpin).inv() * Rot.from_matrix(R)).as_rotvec())).as_matrix()
        TL[t] = ((1 - w) * np.r_[pin_xy, pin_z] + w * np.r_[p[:2] + travel, p[2]], Rt)
    sole_pin = pin_xy + (SOLE[:, :2] @ Rpin[:2, :2].T)
    hull = sole_pin[ConvexHull(sole_pin).vertices]  # counter-clockwise
    print(f"[posture] pin: sole ({100 * pin_xy[0]:.1f}, {100 * pin_xy[1]:.1f}) cm, heading {np.degrees(pin_yaw):.1f} deg; gap to the right sole before the kick "
          f"{1000 * gap0:.1f} mm -> {1000 * gap(pin_xy):.1f} mm (moved {1000 * nudge:.0f} mm); travel vector ({100 * travel[0]:+.1f}, {100 * travel[1]:+.1f}) cm; "
          f"frames {e0}-{e1} re-solved, {e1 + 1}-{T - 1} moved")

    # ---- 2. pelvis tilt ----
    r_src = Rot.from_quat(q0[:, [4, 5, 6, 3]])
    zb = r_src.apply([0, 0, 1.0])
    theta = np.arccos(np.clip(zb[:, 2], -1, 1))
    wa, wb, wc, wd = a.tilt_window
    wt = ramp(fr, wa, wb) * (1 - ramp(fr, wc, wd))
    peak = float(np.degrees(theta[wb:wc + 1].max()))
    scale = min(1.0, a.tilt_peak / peak)
    theta_new = theta * (1 - (1 - scale) * wt)
    axis = np.cross([0, 0, 1.0], zb)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    r_new = Rot.from_rotvec(axis * (theta_new - theta)[:, None]) * r_src
    quat_new = r_new.as_quat()[:, [3, 0, 1, 2]]
    quat_new[np.sum(quat_new * q0[:, 3:7], axis=1) < 0] *= -1  # same hemisphere as the source
    same = wt < 1e-12
    quat_new[same] = q0[same, 3:7]

    # ---- 3. pelvis shift for the centre of mass; legs by inverse kinematics ----
    clear = low["right"] - floor
    lift = np.clip((clear - a.clearance[0]) / (a.clearance[1] - a.clearance[0]), 0.0, 1.0)
    lift = 0.5 - 0.5 * np.cos(np.pi * lift)
    apex = k0 + int(np.argmax(clear[k0:k1 + 1]))

    wland = ramp(fr, k1 - a.land_blend, k1 - 1)  # the kicking foot leaves the pelvis for its landing place
    ext = np.where(fr <= apex, lift, 1 - wland)  # weight of the leg-extension rule below
    ext[:k0 + 1] = 0
    ext[k1:] = 0
    hip_b = rb.m.body("right_hip_pitch_link").id

    def hip_pos(qq):
        rb.set(qq)
        return rb.d.xpos[hip_b].copy()

    leg_len = np.array([np.linalg.norm(S["right"][t][0] - hip_pos(q0[t])) for t in range(T)])  # source hip-ankle distance

    def foot_offset(dsh):
        o = np.zeros((T, 2))
        for t in range(k0, apex + 1):  # rising: with the pelvis
            o[t] = lift[t] * dsh[t]
        for t in range(apex + 1, k1 + 1):  # coming down: over to the travel vector in the last frames
            o[t] = (1 - wland[t]) * dsh[t] + wland[t] * travel
        o[k1:] = travel
        return o

    def solve(dsh):
        q = q0.copy()
        off = foot_offset(dsh)
        res = np.zeros((T, 4))
        com = np.zeros((T, 3))
        prev = {s: q0[e0, rb.col[s]].copy() for s in S}
        for t in range(e0, e1 + 1):
            q[t, :2] = q0[t, :2] + dsh[t]
            q[t, 3:7] = quat_new[t]
            rb.d.qpos[:] = rb.m.qpos0
            pr, Rr = S["right"][t]
            tr = np.r_[pr[:2] + off[t], pr[2]]
            if ext[t] > 0:  # same hip-ankle distance as the source at the source's foot height: the kick stays as straight
                h = hip_pos(q[t])
                u = tr[:2] - h[:2]
                r = np.linalg.norm(u)
                r_keep = np.sqrt(max(leg_len[t] ** 2 - (tr[2] - h[2]) ** 2, 0.0))
                tr[:2] = h[:2] + u / max(r, 1e-9) * ((1 - ext[t]) * r + ext[t] * r_keep)
            for s, (tp, tR) in (("left", TL[t]), ("right", (tr, Rr))):
                q[t, rb.col[s]] = prev[s]
                ep, er = rb.leg_ik(q[t], s, tp, tR, prev[s])
                res[t, 0 if s == "left" else 2], res[t, 1 if s == "left" else 3] = ep, er
                prev[s] = q[t, rb.col[s]].copy()
            com[t] = rb.com(q[t])
        return q, res, com

    ss = np.zeros(T, bool)
    ss[k0 + 1:k1] = True  # kicking foot in the air
    dsh = np.zeros((T, 2))
    dsh[tail:] = travel
    dsh[k1:tail] = ramp(fr[k1:tail], k1 - 1, tail)[:, None] * travel
    target = a.com_margin + 0.004  # the smoothing takes a little back
    for it in range(a.iters):
        q, res, com = solve(dsh)
        marg = np.array([hull_margin(com[t, :2], hull) for t in range(T)])
        need = np.zeros((T, 2))
        for t in np.flatnonzero(ss):
            need[t] = inset_project(com[t, :2], hull, target) - com[t, :2]
        print(f"[posture] iteration {it}: CoM margin in single support min {100 * marg[ss].min():+.1f} cm, median {100 * np.median(marg[ss]):+.1f} cm; "
              f"largest correction {100 * np.linalg.norm(need, axis=1).max():.1f} cm, shift max {100 * np.linalg.norm(dsh, axis=1).max():.1f} cm")
        if np.linalg.norm(need, axis=1).max() < 5e-4:
            break
        raw = dsh + need / 0.85
        sched = np.tile(travel, (T, 1))
        sched[:l0] = 0
        sched[k0 + 1:k1] = raw[k0 + 1:k1]
        sched[l0:k0 + 1] = ramp(fr[l0:k0 + 1], l0, k0 + 1)[:, None] * raw[k0 + 1]
        r_out = ramp(fr[k1:k1 + a.shift_out + 1], k1 - 1, k1 + a.shift_out)[:, None]
        sched[k1:k1 + a.shift_out + 1] = (1 - r_out) * raw[k1 - 1] + r_out * travel
        dsh = gaussian_filter1d(sched, a.smooth, axis=0, mode="nearest") if a.smooth > 0 else sched
        dsh[:l0] = 0
        dsh[tail:] = travel
    q, res, com = solve(dsh)
    marg = np.array([hull_margin(com[t, :2], hull) for t in range(T)])

    # ---- report ----
    def tilt_of(qq):
        return np.degrees(np.arccos(np.clip(Rot.from_quat(qq[:, [4, 5, 6, 3]]).apply([0, 0, 1.0])[:, 2], -1, 1)))

    def jd(qq, j):
        return np.degrees(qq[:, 7 + names.index(j)])

    com0 = np.array([rb.com(q0[t]) for t in range(T)])
    hull_src = []
    for t in range(T):
        p, R = S["left"][t]
        pts = (p + SOLE @ R.T)[:, :2]
        hull_src.append(hull_margin(com0[t, :2], pts[ConvexHull(pts).vertices]))
    hull_src = np.array(hull_src)
    ank = {tag: np.array([rb.foot(qq[t], "right")[0] for t in range(k0, k1 + 1)]) for tag, qq in (("before", q0), ("after", q))}
    floor_a = min(rb.foot(q0[t], "right")[0][2] for t in range(T))
    rep = dict(
        frames=dict(pre_step=a.pre_step, stance_land=a.stance_land, stance_next=a.stance_next, kick=a.kick, apex=int(apex), resolved=[e0, e1]),
        pin=dict(xy=pin_xy.tolist(), yaw_deg=float(np.degrees(pin_yaw)), moved_from_landing_cm=float(100 * np.linalg.norm(d_xy)),
                 turned_from_landing_deg=float(np.degrees(d_yaw)), nudged_mm=float(1000 * nudge), travel_vector_cm=(100 * travel).tolist()),
        pelvis_tilt_peak=[float(tilt_of(q0)[k0:k1 + 1].max()), float(tilt_of(q)[k0:k1 + 1].max())], tilt_scale=float(scale),
        stance_hip_pitch_min=[float(jd(q0, "left_hip_pitch_joint")[k0:k1 + 1].min()), float(jd(q, "left_hip_pitch_joint")[k0:k1 + 1].min())],
        stance_hip_roll_max=[float(jd(q0, "left_hip_roll_joint")[k0:k1 + 1].max()), float(jd(q, "left_hip_roll_joint")[k0:k1 + 1].max())],
        stance_hip_yaw=[[float(jd(qq, "left_hip_yaw_joint")[k0:k1 + 1].min()), float(jd(qq, "left_hip_yaw_joint")[k0:k1 + 1].max())] for qq in (q0, q)],
        stance_knee=[[float(jd(qq, "left_knee_joint")[k0:k1 + 1].min()), float(jd(qq, "left_knee_joint")[k0:k1 + 1].max())] for qq in (q0, q)],
        stance_ankle_roll=[[float(jd(qq, "left_ankle_roll_joint")[k0:k1 + 1].min()), float(jd(qq, "left_ankle_roll_joint")[k0:k1 + 1].max())] for qq in (q0, q)],
        kick_hip_roll_min=[float(jd(q0, "right_hip_roll_joint")[k0:k1 + 1].min()), float(jd(q, "right_hip_roll_joint")[k0:k1 + 1].min())],
        kick_knee_min=[float(jd(q0, "right_knee_joint")[k0:k1 + 1].min()), float(jd(q, "right_knee_joint")[k0:k1 + 1].min())],
        kick_apex_ankle_cm=[float(100 * (ank["before"][:, 2].max() - floor_a)), float(100 * (ank["after"][:, 2].max() - floor_a))],
        kick_reach_from_stance_cm=[float(100 * np.linalg.norm(ank["before"][apex - k0, :2] - S["left"][apex][0][:2])),
                                   float(100 * np.linalg.norm(ank["after"][apex - k0, :2] - pin_xy))],
        com_margin_single_support_cm=dict(before=[float(100 * hull_src[ss].min()), float(100 * np.median(hull_src[ss]))],
                                          after=[float(100 * marg[ss].min()), float(100 * np.median(marg[ss]))]),
        pelvis_shift_max_cm=float(100 * np.linalg.norm(dsh, axis=1).max()), pelvis_shift_at_touchdown_cm=float(100 * np.linalg.norm(dsh[k1])),
        pelvis_travel_in_kick_cm=[float(100 * np.linalg.norm(q0[k0:k1 + 1, :2] - q0[k0, :2], axis=1).max()),
                                  float(100 * np.linalg.norm(q[k0:k1 + 1, :2] - q[k0, :2], axis=1).max())],
        stance_foot_source_cm_deg=dict(moved=float(100 * max(np.linalg.norm(S["left"][t][0][:2] - S["left"][k0][0][:2]) for t in range(k0, k1 + 1))),
                                       turned=float(np.degrees(np.ptp(yaw["left"][k0:k1 + 1])))),
        ik_residual_max=dict(left_mm=float(1000 * res[:, 0].max()), left_deg=float(np.degrees(res[:, 1].max())),
                             right_mm=float(1000 * res[:, 2].max()), right_deg=float(np.degrees(res[:, 3].max()))),
    )
    vel0, vel1 = np.abs(np.gradient(q0[:, 7:], dt, axis=0)), np.abs(np.gradient(q[:, 7:], dt, axis=0))
    rep["joint_speed_max_rad_s"] = {names[j]: [float(vel0[:, j].max()), float(vel1[:, j].max())] for j in range(len(names))
                                    if vel1[:, j].max() > vel0[:, j].max() + 1e-6}
    print(json.dumps(rep, indent=1))

    # ---- write (converter conventions) ----
    mc = mujoco.MjModel.from_xml_path(str(REPO / CONV_MJCF))
    assert [mc.joint(i).name for i in range(1, mc.njnt)] == names
    q[:e0] = q0[:e0]
    q[e1 + 1:] = q0[e1 + 1:]
    q[e1 + 1:, :2] += travel
    samev = np.abs(q - q0) < 1e-13
    q[samev] = q0[samev]
    qvel = src["joint_vel"] + (converter_qvel(q, dt) - converter_qvel(q0, dt))
    old = forward_kinematics(mc, q0, src["joint_vel"])
    new = forward_kinematics(mc, q, qvel)
    for k in ("body_pos_w", "body_quat_w"):
        assert np.abs(old[k] - src[k]).max() < 1e-9, f"{k}: the conversion model does not reproduce the clip"
    out = dict(src)
    out["joint_pos"], out["joint_vel"] = q.astype(src["joint_pos"].dtype), qvel.astype(src["joint_vel"].dtype)
    for k in BODY_KEYS:
        out[k] = (src[k] + (new[k] - old[k])).astype(src[k].dtype)
    np.savez(a.out, **out)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    print(f"[posture] wrote {a.out}")


if __name__ == "__main__":
    main()
