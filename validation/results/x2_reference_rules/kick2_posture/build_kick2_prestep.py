#!/usr/bin/env python3
"""Per-clip adjustment of the X2 kick2 reference, the step before the second kick: a step the robot can take.

What the clip asks for between the right foot's landing (clip frame 169) and the lift-off of the kick (203), and what
the teacher of the posture-edited reference did with it (landing_check, 2026-12-11):
  * the left foot goes 33 cm to its place for the kick in 0.2 s (frames 188-198) without leaving the floor (lowest
    sole point <= 12 mm: the common rules keep it as a slide on the floor, not as a step);
  * in the same frames (193-200) the right foot, which carries the weight, slides 11 cm backwards;
  * the centre of mass stops in 0.08 s at the end of it (LIPM zero-moment point 25-29 cm outside both soles).
  The teacher moves the left foot 14 cm, starts the kick with the stance foot 17 cm behind and 11 cm wider than the
  reference and tips towards the kicking side during the whole kick.

The edit (after build_kick2_posture.py, before apply_reference_rules.py):
  1 Right foot planted. From its landing to the lift-off of the kick the right foot stays where it lands: from
    --right-hold (the last frame before the clip slides it) its horizontal place and heading are kept, the tilt and
    the height stay the clip's until it settles flat there (--flatten). Once the left foot is down (--right-heel-off)
    it lifts its heel in place: it turns about its toe up to the clip's own heel-up angle at the lift-off, as the clip
    does while it slides (the stance ankle is at its dorsiflexion limit in the crouch before the kick, so a flat right
    foot is out of the leg's reach there and the common rules would move the whole phase 12 cm for it). The kicking
    foot then lifts as in the clip and goes over to the clip's path in --kick-blend frames (it starts further forward,
    so it is slower there, never faster).
    --right-place moves that place (sole centre, heading) from the clip's landing: the common rules move a pinned phase
    that the leg cannot reach with a flat foot, and the plan of 3 has to know where the foot will stand, so the
    placement the rules report is given here and comes in over the right foot's own step before (frames --right-liftoff
    to --right-land).
  2 A real step. The left foot is held where its pivot ends (--left-hold), lifts off at --left-step[0], rises to
    --clearance and comes down flat on the kick's stance place at --left-step[1] (the place and heading the clip has
    in --left-pin: the pin of the posture edit, unchanged), at constant horizontal speed.
  3 Centre of mass by the zero-moment point. The horizontal path of the centre of mass in --window is planned again
    (quadratic programme, smallest jerk, close to the source) so that the LIPM zero-moment point
    c - z_c / (g + z_c'') c'' stays --zmp-margin inside the support of every frame: both soles before the lift-off,
    the right sole during the step, both soles after it, the left sole once the kick has lifted off. Outside the
    window the path is the clip's. The pelvis is moved horizontally to put the whole-body centre of mass on that
    path (height and orientation untouched); both legs are re-solved by inverse kinematics; arms and waist untouched.

usage (retargeting python, repo root):
  python -B build_kick2_prestep.py IN.npz OUT.npz [--left-step 180 195] [--clearance 0.055] [--report OUT.json]
  python -B build_kick2_prestep.py IN.npz - --scan 176 198     (plans only: every step timing in that range, no clip)
The build is repeated with the common rules in between (kick2_posture/README_ko.md): 1 build, rules -> the rules report
where they put the right foot's phase; 2 build with --right-place, rules, until they leave it where it is; 3 build with
--feet-from that output, rules.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import cvxpy as cp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kick2_posture import (BODY_KEYS, CONV_MJCF, REPO, SOLE, Robot, converter_qvel, forward_kinematics,  # noqa: E402
                                 hull_margin, ramp, smootherstep)

GRAV = 9.81
PIN_Z = float(-SOLE[0, 2])  # ankle height of a flat sole on z = 0
CL = np.array([0.5 * (SOLE[:-1, 0].min() + SOLE[:-1, 0].max()), 0.0, SOLE[0, 2]])  # sole centre in the ankle frame (as the common rules)


def place(pose, dxy, dyaw):
    """The pose with its sole centre moved by dxy and its heading turned by dyaw about the vertical through the centre."""
    pos, R = pose
    R2 = Rot.from_euler("z", dyaw).as_matrix() @ R
    return pos + R @ CL + np.r_[dxy, 0.0] - R2 @ CL, R2


def flat(xy, yaw, z=PIN_Z):
    return np.r_[xy, z], Rot.from_euler("z", yaw).as_matrix()


def sole_xy(pose):
    pos, R = pose
    return pos[:2] + SOLE[:, :2] @ R[:2, :2].T


def hull_of(points):
    return points[ConvexHull(points).vertices]  # counter-clockwise


def halfplanes(poly):
    """Inward unit normals n and offsets b of a counter-clockwise convex polygon: inside <=> n @ p - b >= 0."""
    n, b = [], []
    for i in range(len(poly)):
        a, c = poly[i], poly[(i + 1) % len(poly)]
        e = c - a
        nn = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        n.append(nn)
        b.append(nn @ a)
    return np.array(n), np.array(b)


def blend_pose(a, b, w):
    """Pose a -> pose b with weight w (position linear, rotation along the geodesic)."""
    (pa, Ra), (pb, Rb) = a, b
    Rt = (Rot.from_matrix(Ra) * Rot.from_rotvec(w * (Rot.from_matrix(Ra).inv() * Rot.from_matrix(Rb)).as_rotvec())).as_matrix()
    return (1 - w) * pa + w * pb, Rt


def plan_com(com, support, wa, wb, margin, dt, w_src, w_slack, lock=3):
    """LIPM plan of the horizontal CoM path in frames wa..wb (the clip's outside): smallest jerk, close to the clip's,
    zero-moment point margin inside support[t] (dict frame -> polygon) up to a penalised slack. Returns path, zmp, slack."""
    T = len(com)
    zdd = savgol_filter(com[:, 2], 9, 3, deriv=2, delta=dt)
    k = np.clip(com[:, 2] / (GRAV + zdd), 0.03, 0.10)
    a0, a1 = wa - lock, wb + lock
    n = a1 - a0 + 1
    c = cp.Variable((n, 2))
    src = savgol_filter(com[:, :2], 9, 3, axis=0)[a0:a1 + 1]
    cons = [c[:lock] == com[a0:a0 + lock, :2], c[n - lock:] == com[a1 - lock + 1:a1 + 1, :2]]
    acc = (c[2:] - 2 * c[1:-1] + c[:-2]) / dt ** 2  # frames a0+1 .. a1-1
    jerk = (c[3:] - 3 * c[2:-1] + 3 * c[1:-2] - c[:-3]) / dt ** 3
    frames = sorted(t for t in support if wa <= t <= wb)  # the frames outside are the clip's own
    s = cp.Variable(len(frames), nonneg=True)
    for i, t in enumerate(frames):
        nrm, b = halfplanes(support[t])
        j = t - a0
        z = c[j] - k[t] * acc[j - 1]
        cons.append(nrm @ z - b >= margin - s[i])
    obj = 1e-6 * cp.sum_squares(jerk) + w_src * cp.sum_squares(c - src) + w_slack * cp.sum_squares(s) + 0.1 * w_slack * cp.sum(s)
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL if "CLARABEL" in cp.installed_solvers() else None)
    path = com[:, :2].copy()
    path[a0:a1 + 1] = c.value
    zmp = np.full((T, 2), np.nan)
    acc_v = (path[2:] - 2 * path[1:-1] + path[:-2]) / dt ** 2
    zmp[1:-1] = path[1:-1] - k[1:-1, None] * acc_v
    slack = {t: float(s.value[i]) for i, t in enumerate(frames)}
    return path, zmp, slack, prob.status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("motion")
    ap.add_argument("out")
    ap.add_argument("--right-hold", type=int, default=189, help="right foot: last frame before the clip slides it; its place and heading are kept from here")
    ap.add_argument("--right-land", type=int, default=169, help="right foot: first frame on the floor")
    ap.add_argument("--kick-liftoff", type=int, default=203, help="right foot: last frame on the floor before the kick")
    ap.add_argument("--right-place", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("DX_MM", "DY_MM", "DYAW_DEG"),
                    help="where the right foot stands from its landing to the kick: sole centre and heading relative to the clip's landing "
                         "(the placement the common rules report for the phase, so that they find it in reach as it is)")
    ap.add_argument("--right-liftoff", type=int, default=152, help="right foot: lift-off of the step that ends at --right-land (the placement comes in over it)")
    ap.add_argument("--flatten", type=int, default=8, help="frames before --right-hold over which the right foot settles flat on its place")
    ap.add_argument("--right-heel-off", type=int, default=None, help="right foot: first frame of the heel-off in place (default: the left foot's touchdown)")
    ap.add_argument("--both-after", type=int, default=2, help="frames after the left foot's touchdown in which the right foot still carries weight")
    ap.add_argument("--kick-blend", type=int, default=14, help="frames after the lift-off over which the kicking foot goes over to the clip's path")
    ap.add_argument("--left-hold", type=int, nargs=2, default=[166, 174], help="left foot: blend from the clip's pivot to the clip's pose at the second frame, held from there")
    ap.add_argument("--left-step", type=int, nargs=2, default=[180, 195], help="left foot: last frame on the floor, first frame back on it")
    ap.add_argument("--left-pin", type=int, nargs=2, default=[200, 203], help="frames at which the clip has the left foot on its place for the kick")
    ap.add_argument("--clearance", type=float, default=0.055, help="largest height of the left sole in the step (m)")
    ap.add_argument("--apex-before", type=int, default=9, help="frames before the touchdown at which the step is highest")
    ap.add_argument("--source-step", type=int, nargs=2, default=[188, 198], help="the clip's own step of the left foot (for the 'before' column of the report)")
    ap.add_argument("--unload", type=int, default=1, help="frames before a lift-off in which the lifting foot carries nothing (and the landing foot in its first frame)")
    ap.add_argument("--window", type=int, nargs=2, default=[170, 203], help="frames in which the CoM path is planned again (from the first frame with both feet down)")
    ap.add_argument("--zmp-margin", type=float, default=0.015, help="LIPM zero-moment point this far inside the support (m)")
    ap.add_argument("--w-src", type=float, default=2.0, help="weight of the distance to the clip's CoM path in the plan")
    ap.add_argument("--w-slack", type=float, default=1e4, help="weight of the zero-moment-point slack in the plan")
    ap.add_argument("--feet-from", default=None, metavar="RULES_OUTPUT.npz",
                    help="the common rules' output of an earlier build with the same step: its feet (not this edit's own targets) carry the supports "
                         "of the plan and the legs for which the pelvis shift is solved, so that the centre of mass is on the plan after the rules "
                         "have shaped the step (they blend the foot out of and on to its pins, which moves the swing leg's mass)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--scan", type=int, nargs=2, default=None, help="plans only: every lift-off / touchdown pair in this frame range")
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
    S = {s: [rb.foot(q0[t], s) for t in range(T)] for s in ("left", "right")}
    yaw = {s: np.unwrap(np.array([np.arctan2(R[1, 0], R[0, 0]) for _, R in S[s]])) for s in S}
    low = {s: np.array([(p + SOLE @ R.T)[:, 2].min() for p, R in S[s]]) for s in S}
    com0 = np.array([rb.com(q0[t]) for t in range(T)])
    r1, k0 = a.right_land, a.kick_liftoff
    h0, h1 = a.left_hold
    wa, wb = a.window

    # ---- 1. right foot: planted from its landing to the lift-off of the kick ----
    g1, r0 = a.right_hold, a.right_liftoff
    rp_xy, rp_yaw = 1e-3 * np.array(a.right_place[:2]), float(np.radians(a.right_place[2]))
    moved_r = bool(np.abs(a.right_place).max() > 0)
    centre = lambda pose: (pose[0] + pose[1] @ CL)[:2]  # noqa: E731
    TR = [(p.copy(), R.copy()) for p, R in S["right"]]
    for t in range(r0, g1 + 1):  # the placement comes in over the step and is kept
        w = float(ramp(t, r0, r1 - 1))
        TR[t] = place(S["right"][t], w * rp_xy, w * rp_yaw)
    hold_r_yaw = float(yaw["right"][g1] + rp_yaw)
    hold_r = flat(centre(TR[g1]) - (Rot.from_euler("z", hold_r_yaw).as_matrix() @ CL)[:2], hold_r_yaw)  # flat on the floor, same sole centre and heading
    for t in range(g1 - a.flatten, g1 + 1):  # the clip's foot settles flat on the hold place
        TR[t] = blend_pose(TR[t], hold_r, float(ramp(t, g1 - a.flatten, g1)))
    hf = a.left_step[1] if a.right_heel_off is None else a.right_heel_off
    toe = np.array([SOLE[:-1, 0].max(), 0.0, SOLE[0, 2]])  # front edge of the sole, ankle frame
    toe_w = hold_r[0] + hold_r[1] @ toe
    pitch_k0 = float(np.arcsin(np.clip(-S["right"][k0][1][2, 0], -1, 1)))  # the clip's heel-up angle at the lift-off
    for t in range(g1 + 1, min(T, k0 + a.kick_blend + 1)):
        # heel-off in place: from --right-heel-off the foot turns about its toe (no slide) up to the clip's heel-up angle at the
        # lift-off; around the lift-off it goes over to the clip's own foot, whose horizontal offset from the hold place fades out
        th = pitch_k0 * float(ramp(t, hf, k0))
        Rp = hold_r[1] @ Rot.from_euler("y", th).as_matrix()
        pivot = (toe_w - Rp @ toe, Rp)
        w = 1.0 if t <= k0 else 1.0 - float(ramp(t, k0, k0 + a.kick_blend))
        ref = S["right"][min(t, k0)]
        own = place(S["right"][t], w * (centre(hold_r) - centre(ref)), w * (hold_r_yaw - yaw["right"][min(t, k0)]))
        TR[t] = blend_pose(pivot, own, float(ramp(t, k0 - 3, k0 + 2)))
    d_xy = centre(hold_r) - centre(S["right"][k0])
    d_yaw = float(hold_r_yaw - yaw["right"][k0])
    slide = float(max(np.linalg.norm(S["right"][t][0][:2] - S["right"][g1][0][:2]) for t in range(g1, k0 + 1)))

    # ---- 2. left foot: held, then a step to the kick's stance place ----
    p0, p1 = a.left_pin
    pin = flat(np.median([S["left"][t][0][:2] for t in range(p0, p1 + 1)], axis=0), float(np.median(yaw["left"][p0:p1 + 1])))
    hold_l = flat(S["left"][h1][0][:2], float(yaw["left"][h1]))

    def left_targets(l0, l1):
        TL = [(p.copy(), R.copy()) for p, R in S["left"]]
        for t in range(h0, l0 + 1):
            TL[t] = blend_pose(S["left"][t], hold_l, float(ramp(t, h0, h1)))
        apex = l1 - a.apex_before
        for t in range(l0 + 1, l1):
            # constant horizontal speed from the lift-off to the touchdown: the common rules blend the foot out of its
            # hold pin (4-6 frames) and on to its landing pin (approach weights), which rounds both ends; with a rounded
            # profile here the two blends squeeze the travel into 8 frames (2.5 m/s instead of 1.7 m/s)
            w = (t - l0) / float(l1 - l0)
            z = a.clearance * float(np.sin(0.5 * np.pi * (t - l0) / (apex - l0)) if t <= apex else np.cos(0.5 * np.pi * (t - apex) / (l1 - apex)))
            pos, R = blend_pose(hold_l, pin, w)
            TL[t] = (np.r_[pos[:2], PIN_Z + z], R)
        for t in range(l1, k0 + 1):
            TL[t] = pin
        for t in range(k0 + 1, min(T, k0 + 5)):  # back to the clip's own (pinned) foot
            TL[t] = blend_pose(pin, S["left"][t], float(ramp(t, k0, k0 + 4)))
        return TL

    def supports(TL, l0, l1, TR=TR):
        sup = {}
        for t in range(r1 + 1, k0 + 4):
            kind = support_kind(t, l0, l1)
            pts = {"both": np.vstack([sole_xy(TL[t]), sole_xy(TR[t])]), "right": sole_xy(TR[t]), "left": sole_xy(TL[t])}[kind]
            sup[t] = hull_of(pts)
        return sup

    def support_kind(t, l0, l1):
        if t < l0 - a.unload or l1 < t <= l1 + a.both_after:
            return "both"
        return "right" if t <= l1 else "left"  # after the touchdown the right foot goes on its toe: the left sole alone

    def describe(path, zmp, sup, l0, l1, tag):
        mz = {t: hull_margin(zmp[t], sup[t]) for t in sup if wa <= t <= wb}
        dev = np.linalg.norm(path - com0[:, :2], axis=1)
        vel = np.gradient(path, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)
        ss = [t for t in mz if support_kind(t, l0, l1) == "right"]
        return dict(tag=tag, zmp_margin_min_cm=100 * min(mz.values()), zmp_margin_step_min_cm=100 * min(mz[t] for t in ss),
                    com_moved_max_cm=100 * dev.max(), com_moved_at=int(dev.argmax()), com_speed_max=float(np.linalg.norm(vel[wa:wb + 1], axis=1).max()),
                    com_acc_max=float(np.linalg.norm(acc[wa:wb + 1], axis=1).max()), margins={int(t): round(100 * v, 2) for t, v in mz.items()})

    if a.scan:
        print(f"[step] right foot held at ({100 * hold_r[0][0]:.1f}, {100 * hold_r[0][1]:.1f}) cm; left pin ({100 * pin[0][0]:.1f}, {100 * pin[0][1]:.1f}) cm; "
              f"left hold ({100 * hold_l[0][0]:.1f}, {100 * hold_l[0][1]:.1f}) cm")
        print(" lift-off touchdown | step s | plan: ZMP margin min cm (in the step) | slack sum cm | CoM moved max cm (frame) | CoM speed / acc max | status")
        for l0 in range(a.scan[0], a.scan[1] - 8, 2):
            for l1 in range(l0 + 10, a.scan[1] + 1, 2):
                TL = left_targets(l0, l1)
                sup = supports(TL, l0, l1)
                path, zmp, slack, status = plan_com(com0, sup, wa, wb, a.zmp_margin, dt, a.w_src, a.w_slack)
                d = describe(path, zmp, sup, l0, l1, "")
                used = {t: round(100 * v, 1) for t, v in slack.items() if v > 1e-4}
                print(f" {l0:4d} {l1:4d} | {dt * (l1 - l0):.2f} | {d['zmp_margin_min_cm']:+5.1f} ({d['zmp_margin_step_min_cm']:+5.1f}) | {100 * sum(slack.values()):6.1f} | "
                      f"{d['com_moved_max_cm']:5.1f} ({d['com_moved_at']}) | {d['com_speed_max']:.2f} m/s {d['com_acc_max']:.1f} m/s2 | {status} {used if len(used) < 8 else len(used)}")
        return

    l0, l1 = a.left_step
    TL = left_targets(l0, l1)
    FL, FR = TL, TR  # the feet that carry the plan and the pelvis shift
    if a.feet_from:
        with np.load(a.feet_from, allow_pickle=False) as f:
            qf = np.array(f["joint_pos"], float)
        assert qf.shape == q0.shape
        FL, FR = ([rb.foot(qf[t], s) for t in range(T)] for s in ("left", "right"))
        print(f"[step] feet of {a.feet_from}: left pin {1000 * np.linalg.norm(FL[k0][0][:2] - TL[k0][0][:2]):.0f} mm, right hold "
              f"{1000 * np.linalg.norm(FR[g1][0][:2] - TR[g1][0][:2]):.0f} mm from this edit's own targets")
    sup = supports(FL, l0, l1, FR)
    path, zmp, slack, status = plan_com(com0, sup, wa, wb, a.zmp_margin, dt, a.w_src, a.w_slack)
    plan = describe(path, zmp, sup, l0, l1, "plan")
    print(f"[step] right foot held at ({100 * hold_r[0][0]:.1f}, {100 * hold_r[0][1]:.1f}) cm, heading {np.degrees(hold_r_yaw):.1f} deg "
          f"(the clip slides it {100 * slide:.1f} cm before the kick); left foot held at ({100 * hold_l[0][0]:.1f}, {100 * hold_l[0][1]:.1f}) cm from frame {h1}, "
          f"step {l0}-{l1} ({dt * (l1 - l0):.2f} s, {100 * np.linalg.norm(pin[0][:2] - hold_l[0][:2]):.1f} cm, {100 * a.clearance:.1f} cm high) to the pin "
          f"({100 * pin[0][0]:.1f}, {100 * pin[0][1]:.1f}) cm")
    print(f"[step] plan ({status}): ZMP margin min {plan['zmp_margin_min_cm']:+.1f} cm (in the step {plan['zmp_margin_step_min_cm']:+.1f} cm), slack sum {100 * sum(slack.values()):.1f} cm, "
          f"CoM moved up to {plan['com_moved_max_cm']:.1f} cm (frame {plan['com_moved_at']}), CoM speed max {plan['com_speed_max']:.2f} m/s, acceleration max {plan['com_acc_max']:.1f} m/s2")

    # ---- 3. pelvis shift that puts the whole-body CoM on the plan; legs by inverse kinematics ----
    e0, e1 = min(h0, r1 - 1, wa, r0 if moved_r else wa) - 1, max(k0 + a.kick_blend, wb) + 1

    def solve(dsh, TL=TL, TR=TR):
        q = q0.copy()
        res = np.zeros((T, 4))
        com = com0.copy()
        prev = {s: q0[e0, rb.col[s]].copy() for s in S}
        for t in range(e0, e1 + 1):
            q[t, :2] = q0[t, :2] + dsh[t]
            rb.d.qpos[:] = rb.m.qpos0
            for s, (tp, tR) in (("left", TL[t]), ("right", TR[t])):
                q[t, rb.col[s]] = prev[s]
                ep, er = rb.leg_ik(q[t], s, tp, tR, prev[s])
                res[t, 0 if s == "left" else 2], res[t, 1 if s == "left" else 3] = ep, er
                prev[s] = q[t, rb.col[s]].copy()
            com[t] = rb.com(q[t])
        return q, res, com

    dsh = np.zeros((T, 2))
    for it in range(a.iters):
        q, res, com = solve(dsh, FL, FR)
        err = path - com[:, :2]  # outside the window the plan is the clip's own path (the kicking foot starts from another place)
        err[:e0] = 0
        err[e1 + 1:] = 0
        print(f"[step] iteration {it}: CoM off the plan max {1000 * np.linalg.norm(err, axis=1).max():.1f} mm, pelvis shift max {100 * np.linalg.norm(dsh, axis=1).max():.1f} cm, "
              f"IK residual left {1000 * res[:, 0].max():.1f} mm, right {1000 * res[:, 2].max():.1f} mm")
        if np.linalg.norm(err, axis=1).max() < 5e-5:
            break
        dsh = dsh + err
    _, _, com = solve(dsh, FL, FR)  # the centre of mass with the feet that carry the plan
    q, res, com_own = solve(dsh)  # the clip: this edit's own foot targets, the same pelvis

    # ---- report ----
    acc_c = np.zeros_like(com)
    acc_c[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt ** 2  # as the plan: three-point, unsmoothed
    zdd = savgol_filter(com0[:, 2], 9, 3, deriv=2, delta=dt)
    zmp_c = com[:, :2] - np.clip(com0[:, 2] / (GRAV + zdd), 0.03, 0.10)[:, None] * acc_c[:, :2]
    after = {int(t): round(100 * hull_margin(zmp_c[t], sup[t]), 2) for t in sup}
    acc_s = np.zeros_like(com0)
    acc_s[1:-1] = (com0[2:] - 2 * com0[1:-1] + com0[:-2]) / dt ** 2
    zmp_s = com0[:, :2] - np.clip(com0[:, 2] / (GRAV + zdd), 0.03, 0.10)[:, None] * acc_s[:, :2]
    s0, s1 = a.source_step
    before = {}
    for t in sup:  # the clip's own soles, both / right only (its step) / both / left only
        kind = "both" if (t < s0 - a.unload or s1 < t <= s1 + a.both_after) else ("right" if t <= s1 else "left")
        pts = {"both": np.vstack([sole_xy(S["left"][t]), sole_xy(S["right"][t])]), "right": sole_xy(S["right"][t]), "left": sole_xy(S["left"][t])}[kind]
        before[int(t)] = round(100 * hull_margin(zmp_s[t], hull_of(pts)), 2)
    com_static = {int(t): round(100 * hull_margin(com[t, :2], sup[t]), 2) for t in sup}
    ss = [t for t in sup if support_kind(t, l0, l1) == "right"]
    lowL = np.array([(TL[t][0] + SOLE @ TL[t][1].T)[:, 2].min() for t in range(T)])
    own_off = float(1000 * np.linalg.norm((com_own - com)[e0:e1 + 1, :2], axis=1).max())
    rep = dict(
        frames=dict(right_hold=g1, right_liftoff=r0, right_land=r1, kick_liftoff=k0, kick_blend=a.kick_blend, left_hold=a.left_hold, left_step=[l0, l1],
                    left_pin=a.left_pin, window=a.window, resolved=[e0, e1], right_heel_off=int(hf)),
        right_hold=dict(xy=hold_r[0][:2].tolist(), yaw_deg=float(np.degrees(hold_r_yaw)), source_slide_cm=100 * slide, placement_mm_deg=list(a.right_place),
                        kick_start_offset_cm=(100 * d_xy).tolist(), kick_start_turn_deg=float(np.degrees(d_yaw))),
        left_step=dict(seconds=dt * (l1 - l0), length_cm=float(100 * np.linalg.norm(pin[0][:2] - hold_l[0][:2])), clearance_cm=float(100 * lowL[l0:l1 + 1].max()),
                       source_low_max_mm=float(1000 * (low["left"][188:199].max() - np.quantile(low["left"], 0.2))), pin_xy=pin[0][:2].tolist(),
                       pin_yaw_deg=float(np.degrees(np.arctan2(pin[1][1, 0], pin[1][0, 0])))),
        plan=dict(status=status, zmp_margin_cm=plan["margins"], slack_cm={int(t): round(100 * v, 2) for t, v in slack.items() if v > 1e-5},
                  com_moved_max_cm=plan["com_moved_max_cm"], com_speed_max=plan["com_speed_max"], com_acc_max=plan["com_acc_max"]),
        source=dict(zmp_margin_cm=before, zmp_margin_min_cm=min(before[t] for t in before if wa <= t <= wb),
                    zmp_margin_median_cm=float(np.median([before[t] for t in before if wa <= t <= wb]))),
        result=dict(zmp_margin_cm=after, com_margin_cm=com_static, zmp_margin_window_min_cm=min(after[t] for t in after if wa <= t <= wb), zmp_margin_step_min_cm=min(after[t] for t in ss), zmp_margin_min_cm=min(after.values()),
                    pelvis_shift_max_cm=float(100 * np.linalg.norm(dsh, axis=1).max()), feet_from=a.feet_from, com_with_own_targets_off_mm=own_off, com_off_plan_max_mm=float(1000 * np.linalg.norm((path - com[:, :2])[wa:wb + 1], axis=1).max())),
        ik_residual_max=dict(left_mm=float(1000 * res[:, 0].max()), left_deg=float(np.degrees(res[:, 1].max())),
                             right_mm=float(1000 * res[:, 2].max()), right_deg=float(np.degrees(res[:, 3].max()))),
    )
    vel0, vel1 = np.abs(np.gradient(q0[:, 7:], dt, axis=0)), np.abs(np.gradient(q[:, 7:], dt, axis=0))
    rep["joint_speed_max_rad_s"] = {names[j]: [float(vel0[:, j].max()), float(vel1[:, j].max())] for j in range(len(names))
                                    if vel1[:, j].max() > vel0[:, j].max() + 1e-6}
    knee = {s: np.degrees(q[e0:e1 + 1, 7 + names.index(f"{s}_knee_joint")]) for s in S}
    rep["knee_min_deg"] = {s: float(knee[s].min()) for s in S}
    print(json.dumps({k: v for k, v in rep.items() if k not in ("plan", "result", "source")}, indent=1))
    print("[step] frame | support | ZMP margin clip (own soles and step) / plan / result cm | static CoM margin cm | pelvis shift cm | left sole low cm | CoM speed m/s")
    vel_c = np.gradient(com[:, :2], dt, axis=0)
    for t in sorted(sup):
        kind = support_kind(t, l0, l1)
        print(f"[step] {t:4d} | {kind:5s} | {before[int(t)]:+6.1f} {plan['margins'].get(int(t), float('nan')):+6.1f} {after[int(t)]:+6.1f} | {com_static[int(t)]:+6.1f} | "
              f"({100 * dsh[t, 0]:+5.1f}, {100 * dsh[t, 1]:+5.1f}) | {100 * lowL[t]:5.1f} | {np.linalg.norm(vel_c[t]):.2f}")

    # ---- write (converter conventions) ----
    mc = mujoco.MjModel.from_xml_path(str(REPO / CONV_MJCF))
    assert [mc.joint(i).name for i in range(1, mc.njnt)] == names
    q[:e0] = q0[:e0]
    q[e1 + 1:] = q0[e1 + 1:]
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
    print(f"[step] wrote {a.out}")


if __name__ == "__main__":
    main()
