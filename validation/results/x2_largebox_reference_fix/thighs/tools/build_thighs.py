#!/usr/bin/env python3
"""X2 largebox reference with the hands resting on the thighs (track 1): a deeper stoop than cap22fc, with the arms
carrying part of the upper-body weight, as the G1 teacher does with its hands on its shins.

Source: validation/results/x2_largebox_reference_fix/feetcom/orig_fixed (flat pinned stance feet, CoM >= 4 cm inside
the feet in the holds, original trunk depth 86-94 deg). Edited windows: frames 0-112 (stoop 1) and 198-324 (stoop 2);
frames 112 and 198 come out equal to the source, so 113-197 (carry) keep their joint and body velocities as well.

Contact. The hand collision capsule (wrist_roll_link, r 0.044, axis z -0.08..-0.14; exempt from undesired_contacts)
rests with its distal end-cap on the thigh capsule (hip_yaw_link, r 0.065, axis z -0.04..-0.16) at --gap (2 mm). In
the holds the preferred spot is the outer-top of the thigh 4 cm above the knee joint (axis z = --s, normal --alpha deg
outward from the top); as the trunk rises the spot slides up the thigh (--s-rise at lean <= 30 deg), as a person
pushing off the thighs. The IK lines the hand axis up with the actual contact normal, so a normal force passes through
the wrist centre (where the wrist pitch and roll axes meet): the 2.2 N m wrist pitch / roll motors carry only the
friction part; the force goes along the forearm to the elbow (24 N m) and shoulders (36 N m). The capsules are the
training MJCF ones, identical to the URDF cylinders that IsaacSim turns into capsules (self-collisions on).

Trunk. Per frame the torso turns back about its lateral axis by theta(t) (closed form of build_largebox_reference.trunk:
the pelvis pitches about its hip axis, so the root and everything below the hip-pitch joints keep the source values,
i.e. the feet stay pinned) with waist_pitch at the soft band 0.2826 (--wp-release-frame C2 ramps to the clip value next
to the carry). theta >= theta_min(t) = the larger of (lean <= --hold) and the smallest theta for which the static
support check passes with the arms as built (hands within 5 mm of their thigh are contacts; contact forces in the
friction pyramid minimising the max torque / envelope ratio over the waist and arm joints: <= --ratio-max, and the
least-force solution with waist pitch <= --wp-max and every ratio <= 0.85 must exist). theta(t) is the QP envelope
(least area + third differences) with the new lean L0 - theta rate- and acceleration-limited (--lean-rate deg/s,
--lean-acc deg/s^2: a perfect tracker's waist inertial demand and ZMP), zero with zero slope at the carry boundaries.
theta and the arms are iterated (arms depend on theta, the support check on both).

Arms. 7-DoF IK per frame (tlib.solve_arm_flex: warm-started along time, regularised to the previous frame and to an
elbows-out posture, every other arm geom >= --clear from legs / pelvis / torso / head / the other arm, elbow below the
shoulder, arm geoms >= --floor above the floor, joints inside --band of their range = inside the limits_dof_pos soft
band). Contact weight w(t): 1 in the stoops, C2 ramps to the source arm pose (joint-space blend) at the end of the
stoop-1 rise (--t1-off .. --t1-end) and at the start of the stoop-2 descent (--t2-start .. --t2-on); during the ramps
the contact target lifts off the thigh (--lift) so that the hand clears it.

Velocities / bodies: joint_vel = src + conv_qvel(new) - conv_qvel(src); body arrays = src + FK(new) - FK(src)
(conversion MJCF), as fix_feet_com.py / build_largebox_reference.py; frames whose converter stencil sees no change are
bit-identical.

usage (retargeting python, repo root):
  python -B build_thighs.py OUT.npz [--hold 50 50]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cvxpy as cp
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tlib  # noqa: E402

W1, W2 = (0, 112), (198, 324)
G = {}
W_POST = np.array([0.05, 0.05, 0.05, 0.02, 0.1, 0.1, 0.1])


def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


def schedules(T, a):
    w = np.zeros(T)  # contact weight (1: hands on the thighs)
    r = np.zeros(T)  # waist band weight (1: waist_pitch at 0.2826)
    t = np.arange(T)
    s1 = (t >= W1[0]) & (t <= W1[1])
    w[s1] = 1.0 - smootherstep((t[s1] - a.t1_off) / (a.t1_end - a.t1_off))
    s2 = (t >= W2[0]) & (t <= W2[1])
    w[s2] = smootherstep((t[s2] - a.t2_start) / (a.t2_on - a.t2_start))
    r[s1] = smootherstep((W1[1] - t[s1]) / a.wp_release)
    r[s2] = smootherstep((t[s2] - W2[0]) / a.wp_release)
    lift = a.lift * smootherstep((1.0 - w) / 0.5)  # hands leave the thigh first, then travel
    return w, r, lift


def xpost(side):
    sg = 1.0 if side == "left" else -1.0
    return np.array([-0.4, sg * 0.35, 0.0, -1.0, 0.0, 0.0, 0.0])


def wpt_of(t):
    C = G["C"]
    wp0 = C.q0[t, C.qi["waist_pitch_joint"]]
    band = min(tlib.WP_BAND, wp0)
    return wp0 + G["r"][t] * (band - wp0)


def s_pref(lean, a):
    """Preferred contact height on the thigh: near the knee in the holds, sliding up as the trunk rises."""
    return a.s + (a.s_rise - a.s) * smootherstep((45.0 - lean) / 15.0)


def frame_pose(t, theta, xprev, a, track=None):
    """Frame t: trunk at theta, arms = (1 - w) source + w contact IK (target lifted by lift[t]). Returns q, infos.
    xprev: warm start / continuity target (previous frame); track: smoothed arm trajectory to follow (pass B)."""
    C = G["C"]
    q = C.trunk_pose(t, theta, wpt_of(t))
    w = G["w"][t]
    if w == 0.0:
        return q, None  # arms keep the source joint values
    gap = a.gap + G["lift"][t]
    lean = C.lean(q)
    k = smootherstep((lean - 25.0) / 15.0)  # 1 in the holds; 0 when the trunk is nearly up (little hand force)
    w_al = a.w_al * (0.25 + 0.75 * k)
    wpost = W_POST.copy()
    wpost[4:] *= 1.0 + a.wrist_up * (1.0 - k)  # wrists closer to straight near the transitions (wrist roll speed)
    infos = {}
    for side in tlib.SIDES:
        if track is not None:
            xp, wp = track[side], a.w_track
        else:
            xp, wp = (None if xprev is None else xprev[side]), a.w_prev
        q, info = tlib.solve_arm_flex(C, q, side, gap, s_pref(lean, a), np.radians(a.alpha), xpost(side), wpost, x0=xp,
                                      xprev=xp, w_prev=wp, w_loc=a.w_loc, w_al=w_al, clear=a.clear, band=a.band,
                                      floor_min=a.floor)
        infos[side] = info
    qc = q
    q = qc.copy()
    for side in tlib.SIDES:
        cols = tlib.arm_cols(C, side)
        q[cols] = (1.0 - w) * C.q0[t, cols] + w * qc[cols]
    return q, {"contact_arms": {s: qc[tlib.arm_cols(C, s)].copy() for s in tlib.SIDES}, **infos}


def support(q, a):
    """Static support check of one configuration: (minimax ratio, min-force feasible, n contacts)."""
    C = G["C"]
    cons = []
    for side in tlib.SIDES:
        ph, n, dist = tlib.contact_from_geom(C, q, side)
        if dist <= 0.005:
            cons.append((C.hand_body[side], ph, n))
    r = C.support_lp(q, cons)[0]
    rm = C.support_lp(q, cons, minforce=(0.85, a.wp_max))[0]
    return r, bool(np.isfinite(rm)), len(cons)


def com_need(t, a):
    """Static CoM margin asked for at frame t: --com-min, or the source's own margin - 5 mm where that is lower (the
    1-cm support hull shrinks in step frames, which no trunk edit can change)."""
    cs = G["com_src"][t]
    return a.com_min if not np.isfinite(cs) else min(a.com_min, cs - 0.005)


def support_ok(q, a, t):
    r, feas, _ = support(q, a)
    cm = tlib.BL.measure(q)["com_margin"]
    return r <= a.ratio_max and feas and not (cm < com_need(t, a))


def theta_min_frame(args):
    """Smallest theta >= lo (rad) for which the support check passes at frame t (arms re-solved, warm start xprev)."""
    t, lo, xprev, a = args

    def ok(th):
        q, _ = frame_pose(t, th, xprev, a)
        return support_ok(q, a, t)

    if ok(lo):
        return lo
    prev = lo
    for x in lo + np.radians(np.arange(2.0, 61.0, 2.0)):
        if ok(x):
            hi = x
            break
        prev = x
    else:
        print(f"  frame {t}: no theta up to +60 deg passes the support / CoM check; left at the current value")
        return lo
    for _ in range(9):
        mid = 0.5 * (prev + hi)
        prev, hi = (prev, mid) if ok(mid) else (mid, hi)
    return hi


def envelope(lo, L0, edit, zero_idx, a, dt):
    """theta >= lo with the new lean L0 - theta rate / acceleration limited inside the edited windows; least area above
    lo + smooth x squared third differences; theta = 0 at zero_idx (the carry boundaries). Radians."""
    n = len(lo)
    x = cp.Variable(n)
    L = L0 - x
    D1, D2, D3 = (np.diff(np.eye(n), k, axis=0) for k in (1, 2, 3))
    vmax, amax = np.radians(a.lean_rate) * dt, np.radians(a.lean_acc) * dt * dt
    e1 = edit[1:] & edit[:-1]
    e2 = edit[2:] & edit[1:-1] & edit[:-2]
    tmax = np.radians(a.theta_acc) * dt * dt
    sv, sa = cp.Variable(int(e1.sum()), nonneg=True), cp.Variable(int(e2.sum()), nonneg=True)  # slack: L0 itself faster
    st = cp.Variable(int(e2.sum()), nonneg=True)
    cons = [x >= lo, x >= 0, x[np.flatnonzero(~edit)] == 0, x[list(zero_idx)] == 0,
            cp.abs(D1[e1] @ L) <= vmax + sv, cp.abs(D2[e2] @ L) <= amax + sa, cp.abs(D2[e2] @ x) <= tmax + st]
    obj = cp.sum(x - lo) + a.smooth * cp.sum_squares(D3 @ x) + 1e4 * (cp.sum(sv) + cp.sum(sa)) + 1e3 * cp.sum(st)
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.CLARABEL)
    out = np.maximum(np.asarray(x.value), lo)
    out[out < 1e-9] = 0.0
    out[~edit] = 0.0
    out[list(zero_idx)] = 0.0
    return out, float(np.asarray(sv.value).max()), max(float(np.asarray(sa.value).max()), float(np.asarray(st.value).max()))


def window_pass(args):
    """Sequential frames of one window (forward in time, IK warm-started from the previous frame); with `tracks`
    (frame -> side -> arm joints) every frame follows that smoothed trajectory instead."""
    (f0, f1), theta, a, tracks = args
    xprev, qs, infos = None, {}, {}
    for t in range(f0, f1 + 1):
        tr = None if tracks is None else tracks.get(t)
        q, inf = frame_pose(t, theta[t], xprev, a, track=tr)
        if inf is not None:
            xprev = inf["contact_arms"]
        qs[t], infos[t] = q, inf
    return qs, infos


def smooth_tracks(infos, frames, a, dt):
    """Contact-arm trajectories smoothed per window: least squares to the IK + lam x squared second differences, with
    |velocity| <= --vel-share x URDF limit. Returns frame -> side -> joints."""
    C = G["C"]
    vl = G["vlim"]
    out = {}
    for f0, f1 in (W1, W2):
        ts = [t for t in frames if f0 <= t <= f1 and infos.get(t) is not None]
        if len(ts) < 3:
            continue
        for side in tlib.SIDES:
            X = np.array([infos[t]["contact_arms"][side] for t in ts])
            idx = [c - 7 for c in tlib.arm_cols(C, side)]
            x = cp.Variable(X.shape)
            D1, D2 = np.diff(np.eye(len(ts)), 1, axis=0), np.diff(np.eye(len(ts)), 2, axis=0)
            vmax = a.vel_share * vl[idx] * dt
            cons = [cp.abs(D1 @ x) <= np.tile(vmax, (len(ts) - 1, 1))]
            if ts[0] == 0:  # clip start: keep the IK contact pose exactly
                cons.append(x[0] == X[0])
            if ts[-1] == G["C"].T - 1:  # clip end
                cons.append(x[-1] == X[-1])
            cp.Problem(cp.Minimize(cp.sum_squares(x - X) + a.arm_smooth * cp.sum_squares(D2 @ x)), cons).solve(solver=cp.CLARABEL)
            for i, t in enumerate(ts):
                out.setdefault(t, {})[side] = np.asarray(x.value)[i]
    return out


def fix_clearance(t, q, a):
    """Blend frames: if an arm geom comes closer than 3 mm to the body / legs (or the hand into its thigh), move that
    arm the least (least squares) until it clears."""
    C = G["C"]
    m = C.m
    for side in tlib.SIDES:
        pairs, ht = tlib.clearance_pairs(C, side)
        d = C.kin(q)
        need = min(min(mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None) for g1, g2 in pairs) - 0.004,
                   mujoco.mj_geomDistance(m, d, ht[0], ht[1], 0.1, None) - 0.0012)
        if need >= 0:
            continue
        cols = tlib.arm_cols(C, side)
        x0 = q[cols].copy()
        qq = q.copy()

        def res(x):
            qq[cols] = x
            dd = C.kin(qq)
            h = [max(0.0, 0.0045 - mujoco.mj_geomDistance(m, dd, g1, g2, 0.1, None)) for g1, g2 in pairs]
            h.append(max(0.0, 0.0017 - mujoco.mj_geomDistance(m, dd, ht[0], ht[1], 0.1, None)))
            return np.concatenate([x - x0, 50 * np.array(h)])

        sol = tlib.least_squares(res, x0, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=300)
        q[cols] = sol.x
    return q


def eval_frame(args):
    t, q, a = args
    r, feas, nc = support(q, a)
    cm = tlib.BL.measure(q)["com_margin"]
    return r, feas and not (cm < com_need(t, a)), nc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--src", default=tlib.SRC)
    ap.add_argument("--hold", type=float, nargs=2, default=[50.0, 50.0], help="max trunk lean (deg) with the hands on, stoop 1 / 2")
    ap.add_argument("--s", type=float, default=-0.14, help="hold contact spot: thigh capsule axis z (hip_yaw_link, m)")
    ap.add_argument("--s-rise", type=float, default=-0.06, help="contact spot at lean <= 30 deg")
    ap.add_argument("--alpha", type=float, default=45.0, help="contact normal, deg outward from the thigh top")
    ap.add_argument("--gap", type=float, default=0.002)
    ap.add_argument("--lift", type=float, default=0.04)
    ap.add_argument("--clear", type=float, default=0.006)
    ap.add_argument("--floor", type=float, default=0.04)
    ap.add_argument("--band", type=float, default=0.88, help="arm joints inside this share of their range (soft band 0.9)")
    ap.add_argument("--w-prev", type=float, default=0.05)
    ap.add_argument("--w-loc", type=float, default=1.0)
    ap.add_argument("--w-al", type=float, default=0.4)
    ap.add_argument("--ratio-max", type=float, default=0.75)
    ap.add_argument("--wp-max", type=float, default=19.0)
    ap.add_argument("--lean-rate", type=float, default=75.0, help="deg/s")
    ap.add_argument("--lean-acc", type=float, default=250.0, help="deg/s^2")
    ap.add_argument("--theta-acc", type=float, default=300.0, help="deg/s^2, the edit's own angular acceleration (ZMP)")
    ap.add_argument("--com-min", type=float, default=0.03, help="static CoM margin in the 1-cm sole hull (m)")
    ap.add_argument("--t1-off", type=float, default=94.0)
    ap.add_argument("--t1-end", type=float, default=110.0)
    ap.add_argument("--t2-start", type=float, default=200.0)
    ap.add_argument("--t2-on", type=float, default=214.0)
    ap.add_argument("--wp-release", type=float, default=10.0)
    ap.add_argument("--smooth", type=float, default=3e3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--wrist-up", type=float, default=2.0, help="extra wrist posture weight near the transitions")
    ap.add_argument("--w-track", type=float, default=2.0)
    ap.add_argument("--vel-share", type=float, default=0.7)
    ap.add_argument("--arm-smooth", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args(argv)
    t_start = time.time()

    C = tlib.Ctx(a.src)
    T = C.T
    w, r, lift = schedules(T, a)
    import xml.etree.ElementTree as ET
    vlim = {j.get("name"): float(j.find("limit").get("velocity")) for j in ET.parse(str(tlib.REPO / "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf")).getroot().iter("joint")
            if j.find("limit") is not None and j.find("limit").get("velocity")}
    G.update(C=C, w=w, r=r, lift=lift, vlim=np.array([vlim[n] for n in C.names]),
             com_src=np.array([tlib.BL.measure(qq)["com_margin"] for qq in C.q0]))
    edit = np.zeros(T, bool)
    edit[W1[0]:W1[1] + 1] = True
    edit[W2[0]:W2[1] + 1] = True
    L0d = np.array([C.lean(q) for q in C.q0])
    L0 = np.radians(L0d)
    hold = np.where(np.arange(T) <= W1[1], a.hold[0], a.hold[1])
    th_hold = np.where(edit, np.radians(np.maximum(L0d - hold, 0.0)), 0.0)
    zero_idx = [W1[1] - 2, W1[1] - 1, W1[1], W2[0], W2[0] + 1, W2[0] + 2]
    lo = th_hold.copy()
    theta, sv, sa = envelope(lo, L0, edit, zero_idx, a, C.dt)
    ctx = mp.get_context("fork")
    log = []
    for it in range(a.iters):
        with ctx.Pool(2) as pool:
            res = pool.map(window_pass, [(W1, theta, a, None), (W2, theta, a, None)])
        infos = {**res[0][1], **res[1][1]}
        frames = sorted({**res[0][0], **res[1][0]})
        tracks = smooth_tracks(infos, frames, a, C.dt)
        with ctx.Pool(2) as pool:  # pass B: follow the smoothed arm trajectories
            res = pool.map(window_pass, [(W1, theta, a, tracks), (W2, theta, a, tracks)])
        qs = {**res[0][0], **res[1][0]}
        infos = {**res[0][1], **res[1][1]}
        with ctx.Pool(a.workers) as pool:
            fixed = pool.starmap(fix_clearance, [(t, qs[t], a) for t in frames])
        qs = dict(zip(frames, fixed))
        with ctx.Pool(a.workers) as pool:
            ev = pool.map(eval_frame, [(t, qs[t], a) for t in frames])
        bad = [t for t, (rr, feas, nc) in zip(frames, ev) if not (rr <= a.ratio_max and feas) and t not in zero_idx]
        worst = max(e[0] for e in ev)
        msg = (f"[{time.time()-t_start:5.0f}s] iter {it}: support fails in {len(bad)} frames {bad[:12]}{'...' if len(bad) > 12 else ''}, "
               f"worst ratio {worst:.2f}; lean-rate slack {np.degrees(sv)/C.dt:.1f} deg/s, acc slack {np.degrees(sa)/C.dt**2:.0f} deg/s2")
        print(msg)
        log.append(msg)
        if not bad:
            break
        prevarm = {}
        for t in bad:
            p = t - 1
            while p >= 0 and (p not in infos or infos[p] is None):
                p -= 1
            prevarm[t] = infos[p]["contact_arms"] if p >= 0 and p in infos and infos[p] is not None else None
        with ctx.Pool(a.workers) as pool:
            tmin = pool.map(theta_min_frame, [(t, theta[t], tracks.get(t, prevarm[t]), a) for t in bad])
        for t, v in zip(bad, tmin):
            lo[t] = max(lo[t], v + np.radians(0.3))
        theta, sv, sa = envelope(lo, L0, edit, zero_idx, a, C.dt)

    q_new = C.q0.copy()
    for t in frames:
        if theta[t] == 0.0 and r[t] == 0.0 and w[t] == 0.0:
            continue  # exactly the source (boundary frames 112 / 198)
        q_new[t] = qs[t]
    for t in (W1[1], W2[0]):
        assert np.array_equal(q_new[t], C.q0[t]), f"boundary frame {t} is not the source"

    # converter conventions
    src, dt = C.src, C.dt
    qv_new = src["joint_vel"] + tlib.E.converter_qvel(q_new, dt) - tlib.E.converter_qvel(C.q0, dt)
    mc = mujoco.MjModel.from_xml_path(tlib.CONV_MJCF)
    fk_new = tlib.E.fk_states(mc, q_new, qv_new)
    fk_old = tlib.E.fk_states(mc, C.q0, src["joint_vel"])
    out = dict(src)
    out["joint_pos"] = q_new.astype(src["joint_pos"].dtype)
    changed = np.abs(q_new - C.q0).max(1) > 0
    # converter stencil: joint / body velocities at t use q[t-1], q[t+1]; untouched frames stay bit-identical
    chv = changed | np.concatenate([changed[1:], [False]]) | np.concatenate([[False], changed[:-1]])
    out["joint_vel"] = np.where(chv[:, None], qv_new, src["joint_vel"]).astype(src["joint_vel"].dtype)
    for k in tlib.E.BODY_KEYS:
        mask = changed if k in ("body_pos_w", "body_quat_w") else chv
        out[k] = np.where(mask[:, None, None], src[k] + fk_new[k] - fk_old[k], src[k]).astype(src[k].dtype)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    meta = {"args": vars(a), "log": log, "theta_deg": np.degrees(theta).round(3).tolist(), "w": w.round(4).tolist(),
            "r": r.round(4).tolist(), "lift": lift.round(4).tolist(), "lean_src": L0d.round(2).tolist(),
            "lean_new": [round(C.lean(q), 2) for q in q_new],
            "ik": {int(t): {s: {k: float(v) for k, v in infos[t][s].items()} for s in tlib.SIDES}
                   for t in infos if infos[t] is not None}}
    with open(str(a.out).replace(".npz", "_build.json"), "w") as f:
        json.dump(meta, f)
    print(f"[{time.time()-t_start:5.0f}s] wrote {a.out}; edited frames {int(changed.sum())}, "
          f"lean max stoop1 {max(meta['lean_new'][:113]):.1f} stoop2 {max(meta['lean_new'][198:]):.1f}")


if __name__ == "__main__":
    main()
