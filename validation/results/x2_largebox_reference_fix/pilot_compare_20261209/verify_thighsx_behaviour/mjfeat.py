#!/usr/bin/env python3
"""Stage 2b (hsretargeting python, mujoco): per-row geometry, self-contacts, torques and hand-force estimate.

usage: python -B mjfeat.py TAG DIR [NPROC]

State per row: pelvis pose (stage 1), joints q = obs + default + b_episode (stage 2a, FK residual ~0.01 mm).
Geometry (training MJCF capsules, same sizes as the URDF cylinders IsaacSim turns into capsules):
  hand capsule (wrist_roll_link) vs own thigh (hip_yaw_link), own shin / brace (knee_link), own hip capsule
  (hip_roll_link) and the other leg; closest points by segment-segment distance; all other self pairs with mj_collision
  (margin 5 mm, parent-child pairs filtered as in IsaacSim).
Torques: commanded PD torque per joint, substep mean over the 4 x 5 ms substeps (q, qd linearly interpolated between the
  pre- and post-step states), clipped at the effort limit; raw (unclipped) first-substep value too.
  Static load: mj_inverse with qvel = qacc = 0, no contacts. Interval ID: mid state, mean velocity, (v1 - v0) / 0.02.
Hand force: tau_ID,u - tau_cmd,u = J_hand,u^T f over the 17 upper-body dofs (waist 3 + arms 14), weighted least squares
  (sigma_j = base_j + 0.1 |tau_cmd,j|), sides with a hand within 10 mm of its thigh / shin; waist pitch equation dropped
  when the waist is at its stop (q >= 0.305). Also NNLS on a friction pyramid (mu 1.0) about the contact normal.
"""
import sys
from multiprocessing import Pool

import mujoco
import numpy as np
from scipy.optimize import nnls

TAG, D = sys.argv[1], sys.argv[2]
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 8
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
DT = 0.02
T = 325
NAMES = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
         "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
         "waist_yaw", "waist_pitch", "waist_roll",
         "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_yaw", "left_wrist_pitch", "left_wrist_roll",
         "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_yaw", "right_wrist_pitch", "right_wrist_roll"]
DEFAULT = np.zeros(29)
DEFAULT[[0, 6]] = -0.312
DEFAULT[[3, 9]] = 0.669
DEFAULT[[4, 10]] = -0.363
DEFAULT[[15, 22]] = 0.2
DEFAULT[16], DEFAULT[23] = 0.2, -0.2
DEFAULT[[18, 25]] = -0.3
_PF90, _PF70, _PF52 = 6.06e-5 * 21.90582**2, 2.21e-5 * 20.0**2, 8.3e-6 * 19.42856**2
_W = 2 * np.pi * 10
KPT = {"hip_pitch": _PF90 * _W**2, "hip_roll": _PF90 * _W**2, "hip_yaw": _PF90 * _W**2, "knee": _PF90 * _W**2,
       "ankle_pitch": _PF70 * _W**2, "ankle_roll": 30.0, "waist_yaw": _PF90 * _W**2, "waist_pitch": 40.0, "waist_roll": 40.0,
       "shoulder_pitch": _PF70 * _W**2, "shoulder_roll": _PF70 * _W**2, "shoulder_yaw": _PF52 * _W**2, "elbow": _PF52 * _W**2,
       "wrist_yaw": _PF52 * _W**2, "wrist_pitch": 20.0, "wrist_roll": 20.0}
KDT = {"hip_pitch": 4 * _PF90 * _W, "hip_roll": 4 * _PF90 * _W, "hip_yaw": 4 * _PF90 * _W, "knee": 4 * _PF90 * _W,
       "ankle_pitch": 4 * _PF70 * _W, "ankle_roll": 2.0, "waist_yaw": 4 * _PF90 * _W, "waist_pitch": 5.0, "waist_roll": 5.0,
       "shoulder_pitch": 4 * _PF70 * _W, "shoulder_roll": 4 * _PF70 * _W, "shoulder_yaw": 4 * _PF52 * _W, "elbow": 4 * _PF52 * _W,
       "wrist_yaw": 4 * _PF52 * _W, "wrist_pitch": 2.0, "wrist_roll": 2.0}
EFT = {"hip_pitch": 118, "hip_roll": 118, "hip_yaw": 118, "knee": 118, "ankle_pitch": 36, "ankle_roll": 24, "waist_yaw": 118,
       "waist_pitch": 24, "waist_roll": 24, "shoulder_pitch": 36, "shoulder_roll": 36, "shoulder_yaw": 24, "elbow": 24,
       "wrist_yaw": 24, "wrist_pitch": 2.2, "wrist_roll": 2.2}
jt = lambda n: n.replace("left_", "").replace("right_", "")  # noqa: E731
KP = np.array([KPT[jt(n)] for n in NAMES])
KD = np.array([KDT[jt(n)] for n in NAMES])
EFF = np.array([float(EFT[jt(n)]) for n in NAMES])
if TAG == "W48":
    EFF[13] = EFF[14] = 48.0
UP = list(range(12, 29))  # upper-body joint indices (dof = 6 + j)
SIG0 = np.array([2.0 if NAMES[j].startswith("waist") else 1.0 if "shoulder_p" in NAMES[j] or "shoulder_r" in NAMES[j]
                 else 0.15 if ("wrist_pitch" in NAMES[j] or "wrist_roll" in NAMES[j]) else 0.5 for j in UP])
SIDES = ("left", "right")


def build(collide):
    spec = mujoco.MjSpec.from_file(XML)
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    if collide:
        for i in range(m.ngeom):
            if m.geom_contype[i] or m.geom_conaffinity[i]:
                m.geom_margin[i] = 0.005
    else:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    return m


def seg_closest(p0, p1, q0, q1):
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c = d1 @ r
    b = d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, np.clip(-c / a, 0, 1)
    elif t > 1:
        t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return p0 + s * d1, q0 + t * d2


class Geo:
    def __init__(self, m):
        G = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        Bd = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.m = m
        self.hand = {s: G(f"{s}_hand_collision") for s in SIDES}
        self.thigh = {s: G(f"{s}_thigh_collision") for s in SIDES}
        self.shin = {s: G(f"{s}_shin_collision") for s in SIDES}
        self.brace = {s: G(f"{s}_linkage_brace_collision") for s in SIDES}
        self.hipc = {s: G(f"{s}_hip_collision") for s in SIDES}
        self.hand_body = {s: Bd(f"{s}_wrist_roll_link") for s in SIDES}
        self.thigh_body = {s: Bd(f"{s}_hip_yaw_link") for s in SIDES}
        self.elbow_body = {s: Bd(f"{s}_elbow_link") for s in SIDES}
        self.sh_body = {s: Bd(f"{s}_shoulder_roll_link") for s in SIDES}
        self.torso = Bd("torso_link")
        self.pelvis = Bd("pelvis")
        self.head = G("head_collision")
        self.floor = G("floor")
        self.feet = {s: [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(f"{s}_foot")] for s in SIDES}
        self.wp_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")]
        # geom categories for mj_collision pairs
        cat = {}
        for g in range(m.ngeom):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if g == self.floor:
                cat[g] = ("floor", "")
            elif "hand" in n:
                cat[g] = ("hand", n.split("_")[0])
            elif "elbow" in n or "wrist_pitch" in n:
                cat[g] = ("forearm", n.split("_")[0])
            elif "shoulder" in n:
                cat[g] = ("upperarm", n.split("_")[0])
            elif "thigh" in n:
                cat[g] = ("thigh", n.split("_")[0])
            elif "shin" in n or "brace" in n:
                cat[g] = ("shin", n.split("_")[0])
            elif "hip_collision" in n:
                cat[g] = ("hip", n.split("_")[0])
            elif "foot" in n:
                cat[g] = ("foot", n.split("_")[0])
            elif n in ("torso_collision", "pelvis_collision", "head_collision"):
                cat[g] = (n.split("_")[0], "")
            else:
                cat[g] = ("other", "")
        self.cat = cat


CATS = ["hand-ownthigh", "hand-ownshin", "hand-hip", "hand-otherleg", "forearm-leg", "upperarm-leg", "arm-trunk",
        "arm-arm", "leg-leg", "head-any", "trunk-leg", "nonfoot-floor", "other", "structural"]
LEGC = ("thigh", "shin", "hip", "foot")
ARMC = ("hand", "forearm", "upperarm")


def classify(ca, cb):
    (a, sa), (b, sb) = ca, cb
    if a == "floor" or b == "floor":
        o = b if a == "floor" else a
        return None if o == "foot" else "nonfoot-floor"
    if {a, b} == {"pelvis", "hip"} or {a, b} == {"shin", "foot"} and sa == sb:
        return "structural"
    if b == "hand" and a != "hand":
        (a, sa), (b, sb) = (b, sb), (a, sa)
    if a == "hand":
        if b == "thigh":
            return "hand-ownthigh" if sa == sb else "hand-otherleg"
        if b == "shin":
            return "hand-ownshin" if sa == sb else "hand-otherleg"
        if b == "hip":
            return "hand-hip" if sa == sb else "hand-otherleg"
        if b == "foot":
            return "hand-otherleg"
        if b in ARMC:
            return "arm-arm"
        if b in ("torso", "pelvis", "head"):
            return "arm-trunk"
        return "other"
    if a in ARMC and b in LEGC or b in ARMC and a in LEGC:
        x = a if a in ARMC else b
        return "forearm-leg" if x == "forearm" else "upperarm-leg"
    if a in ARMC and b in ARMC:
        return "arm-arm"
    if a in ARMC and b in ("torso", "pelvis", "head") or b in ARMC and a in ("torso", "pelvis", "head"):
        return "arm-trunk"
    if a in LEGC and b in LEGC:
        return "leg-leg"
    if a == "head" or b == "head":
        return "head-any"
    if a in ("torso", "pelvis") and b in LEGC or b in ("torso", "pelvis") and a in LEGC:
        return "trunk-leg"
    return "other"


def qvel_of(pq, v, w, qd):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, pq)
    return np.r_[R.reshape(3, 3) @ v, w, qd]


def hand_geom(d, geo, s, which):
    """capsule segment endpoints + radius of geom id."""
    g = which
    m = geo.m
    p, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    ax = R[:, 2] * sz[1]
    return p - ax, p + ax, sz[0]


def pair_dist(d, geo, ga, gb):
    a0, a1, ra = hand_geom(d, geo, None, ga)
    b0, b1, rb = hand_geom(d, geo, None, gb)
    ca, cb = seg_closest(a0, a1, b0, b1)
    v = ca - cb
    L = np.linalg.norm(v)
    return L - ra - rb, ca, cb, v / max(L, 1e-9), ra


def work(args):
    lo, hi = args
    z = np.load(f"{D}/cache/raw_{TAG}.npz")
    bz = np.load(f"{D}/cache/bias_{TAG}.npz")
    sl = slice(lo, hi)
    eid = z["eid"][sl]
    bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
    b = bz["bias"][[bmap[e] for e in eid.tolist()]]
    frame = z["frame"][sl].astype(int)
    q = z["qo"][sl].astype(np.float64) + DEFAULT + b
    nq = z["nqo"][sl].astype(np.float64) + DEFAULT + b
    qd, nqd = z["qd"][sl].astype(np.float64), z["nqd"][sl].astype(np.float64)
    qo, nqo, act = z["qo"][sl].astype(np.float64), z["nqo"][sl].astype(np.float64), z["act"][sl].astype(np.float64)
    pp, pq, npp, npq = (z[k][sl].astype(np.float64) for k in ("pp", "pq", "npp", "npq"))
    w, v, nw, nv = (z[k][sl].astype(np.float64) for k in ("w", "v", "nw", "nv"))
    bpo = z["bp"][sl].reshape(-1, 14, 3)
    Rt_obs, pt_obs = z["Rt"][sl], z["pt"][sl]
    n = hi - lo
    # commanded torques (vectorised)
    raw0 = KP * (act - qo) - KD * qd
    tau_m = np.zeros_like(raw0)
    for k in range(4):
        u = k / 4
        tau_m += np.clip(KP * (act - (qo + u * (nqo - qo))) - KD * (qd + u * (nqd - qd)), -EFF, EFF)
    tau_m /= 4
    mi, mc = build(False), build(True)
    di, dc = mujoco.MjData(mi), mujoco.MjData(mc)
    geo = Geo(mi)
    geoc = Geo(mc)
    o = {k: np.full((n,) + s, np.nan, np.float32) for k, s in (
        ("lean", ()), ("lean_sgn", ()), ("d_thigh", (2,)), ("d_shin", (2,)), ("d_hip", (2,)), ("d_other", (2,)),
        ("c_thigh_loc", (2, 3)), ("n_thigh", (2, 3)), ("hand_axis_ang", (2,)), ("elb_lat", (2,)), ("hand_lat", (2,)),
        ("head_z", ()), ("foot_lo", (2,)), ("static_u", (17,)), ("id_u", (17,)), ("f_lsq", (2, 3)), ("f_nnls", (2, 3)),
        ("fn_lsq", (2,)), ("fn_nnls", (2,)), ("res0", ()), ("res_lsq", ()), ("res_nnls", ()), ("lever", (2,)),
        ("fk_err_torso", ()), ("fk_err_body", ()), ("wp_q", ()), ("sc_min", (len(CATS),)), ("tau_hand_wrist", (2, 2)),
        ("id_valid", ()))}
    T_all = np.zeros((n,), np.int8)
    TRB = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"]
    trb = [mujoco.mj_name2id(mi, mujoco.mjtObj.mjOBJ_BODY, x) for x in TRB]
    jacp = np.zeros((3, mi.nv))
    nxt_ok = z["same_next"][sl] | (z["dones"][sl] > 0)
    for i in range(n):
        di.qpos[:3], di.qpos[3:7], di.qpos[7:] = pp[i], pq[i], q[i]
        di.qvel[:] = 0
        di.qacc[:] = 0
        mujoco.mj_inverse(mi, di)
        st = di.qfrc_inverse[[6 + j for j in UP]].copy()
        o["static_u"][i] = st
        Rt = di.xmat[geo.torso].reshape(3, 3)
        o["lean"][i] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        fx = di.xmat[geo.pelvis].reshape(3, 3)[:, 0].copy()
        fx[2] = 0
        o["lean_sgn"][i] = np.sign(Rt[:, 2] @ fx)
        # validation: torso pose vs stage-1 reconstruction; tracked bodies in torso frame vs observation
        o["fk_err_torso"][i] = np.linalg.norm(di.xpos[geo.torso] - pt_obs[i]) + np.abs(Rt - Rt_obs[i]).max()
        rel = (di.xpos[trb] - di.xpos[geo.torso]) @ Rt
        o["fk_err_body"][i] = np.linalg.norm(rel - bpo[i], axis=1).max()
        o["wp_q"][i] = q[i, 13]
        o["head_z"][i] = di.geom_xpos[geo.head][2]
        for k, s in enumerate(SIDES):
            o["foot_lo"][i, k] = min(di.geom_xpos[g][2] - abs(di.geom_xmat[g][8]) * mi.geom_size[g][1] - mi.geom_size[g][0] for g in geo.feet[s])
            other = SIDES[1 - k]
            dt_, ch, ct, nrm, rh = pair_dist(di, geo, geo.hand[s], geo.thigh[s])
            o["d_thigh"][i, k] = dt_
            o["d_shin"][i, k] = min(pair_dist(di, geo, geo.hand[s], geo.shin[s])[0], pair_dist(di, geo, geo.hand[s], geo.brace[s])[0])
            o["d_hip"][i, k] = pair_dist(di, geo, geo.hand[s], geo.hipc[s])[0]
            o["d_other"][i, k] = min(pair_dist(di, geo, geo.hand[s], g)[0] for g in (geo.thigh[other], geo.shin[other], geo.hipc[other]))
            Rth = di.xmat[geo.thigh_body[s]].reshape(3, 3)
            pc = ct + nrm * mi.geom_size[geo.thigh[s]][0]  # thigh surface point
            o["c_thigh_loc"][i, k] = (pc - di.xpos[geo.thigh_body[s]]) @ Rth
            o["n_thigh"][i, k] = nrm
            Rh = di.xmat[geo.hand_body[s]].reshape(3, 3)
            o["hand_axis_ang"][i, k] = np.degrees(np.arccos(np.clip(-Rh[:, 2] @ -nrm, -1, 1)))
            o["elb_lat"][i, k] = ((di.xpos[geo.elbow_body[s]] - di.xpos[geo.sh_body[s]]) @ Rt)[1] * (1 if s == "left" else -1)
            o["hand_lat"][i, k] = ((di.xpos[geo.hand_body[s]] - di.xpos[geo.torso]) @ Rt)[1] * (1 if s == "left" else -1)
        # self-contacts (mj_collision with 5 mm margin)
        dc.qpos[:] = di.qpos
        mujoco.mj_kinematics(mc, dc)
        mujoco.mj_collision(mc, dc)
        scm = np.full(len(CATS), np.nan)
        for c in range(dc.ncon):
            con = dc.contact[c]
            cat = classify(geoc.cat[con.geom1], geoc.cat[con.geom2])
            if cat is None or con.dist >= 0.005:
                continue
            ci = CATS.index(cat)
            scm[ci] = con.dist if np.isnan(scm[ci]) else min(scm[ci], con.dist)
        o["sc_min"][i] = scm
        # force estimate at the pre-step configuration
        f = frame[i]
        if not (nxt_ok[i] and f + 1 < T):
            continue
        o["id_valid"][i] = 1
        act_sides = [k for k, s in enumerate(SIDES) if min(o["d_thigh"][i, k], o["d_shin"][i, k]) < 0.010]
        Js, nrms = [], []
        for k in act_sides:
            s = SIDES[k]
            dt_, ch, ct, nrm, rh = pair_dist(di, geo, geo.hand[s], geo.thigh[s])
            ds_, ch2, ct2, nrm2, _ = pair_dist(di, geo, geo.hand[s], geo.shin[s])
            if ds_ < dt_:
                ch, nrm = ch2, nrm2
            pc = ch - nrm * rh
            mujoco.mj_jac(mi, di, jacp, None, pc, geo.hand_body[s])
            Js.append(jacp[:, [6 + j for j in UP]].copy())
            nrms.append(nrm)
            # waist-pitch lever of a vertical unit force at the contact point
            o["lever"][i, k] = jacp[2, 6 + 13]
        # interval-mean inverse dynamics
        pqm = pq[i] + npq[i]
        pqm /= np.linalg.norm(pqm)
        di.qpos[:3], di.qpos[3:7], di.qpos[7:] = 0.5 * (pp[i] + npp[i]), pqm, 0.5 * (q[i] + nq[i])
        v0 = qvel_of(pq[i], v[i], w[i], qd[i])
        v1 = qvel_of(npq[i], nv[i], nw[i], nqd[i])
        di.qvel[:] = 0.5 * (v0 + v1)
        di.qacc[:] = (v1 - v0) / DT
        mujoco.mj_inverse(mi, di)
        idu = di.qfrc_inverse[[6 + j for j in UP]].copy()
        o["id_u"][i] = idu
        gap = idu - tau_m[i, UP]
        sig = SIG0 + 0.1 * np.abs(tau_m[i, UP])
        keep = np.ones(17, bool)
        if q[i, 13] >= 0.305:
            keep[UP.index(13)] = False
        wgt = keep / sig
        o["res0"][i] = np.sqrt(np.mean((gap * wgt)[keep] ** 2))
        if not Js:
            continue
        A = np.hstack([J.T for J in Js])  # 17 x 3k
        Aw, gw = A * wgt[:, None], gap * wgt
        fl = np.linalg.lstsq(Aw[keep], gw[keep], rcond=None)[0]
        o["res_lsq"][i] = np.sqrt(np.mean((gw - Aw @ fl)[keep] ** 2))
        # friction pyramid NNLS (mu 1)
        cols, E = [], []
        for kk, nrm in enumerate(nrms):
            t1 = np.cross(nrm, [1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.cross(nrm, [0, 1.0, 0])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(nrm, t1)
            for e in (nrm + t1, nrm - t1, nrm + t2, nrm - t2):
                E.append((kk, e))
                cols.append(Aw[:, 3 * kk:3 * kk + 3] @ e)
        lam, _ = nnls(np.array(cols).T[keep], gw[keep])
        fn = np.zeros((len(nrms), 3))
        for (kk, e), l in zip(E, lam):
            fn[kk] += l * e
        o["res_nnls"][i] = np.sqrt(np.mean((gw - sum(Aw[:, 3 * kk:3 * kk + 3] @ fn[kk] for kk in range(len(nrms))))[keep] ** 2))
        for kk, k in enumerate(act_sides):
            o["f_lsq"][i, k] = fl[3 * kk:3 * kk + 3]
            o["fn_lsq"][i, k] = fl[3 * kk:3 * kk + 3] @ nrms[kk]
            o["f_nnls"][i, k] = fn[kk]
            o["fn_nnls"][i, k] = fn[kk] @ nrms[kk]
            # wrist pitch / roll torque implied by the NNLS force
            tw = Js[kk].T @ fn[kk]
            jw = [UP.index(20 if k == 0 else 27), UP.index(21 if k == 0 else 28)]
            o["tau_hand_wrist"][i, k] = tw[jw]
    o["tau_m"] = tau_m.astype(np.float32)
    o["raw0"] = raw0.astype(np.float32)
    o["q"] = q.astype(np.float32)
    return o


def ref_features():
    z = np.load(f"{D}/cache/raw_{TAG}.npz")
    rq, rr = z["ref_q"], z["ref_root"]
    mi = build(False)
    di = mujoco.MjData(mi)
    geo = Geo(mi)
    o = {k: np.zeros((T,) + s) for k, s in (("lean", ()), ("d_thigh", (2,)), ("d_shin", (2,)), ("c_thigh_loc", (2, 3)),
                                              ("n_thigh", (2, 3)), ("hand_axis_ang", (2,)), ("elb_lat", (2,)), ("hand_lat", (2,)),
                                              ("head_z", ()), ("static_u", (17,)))}
    for f in range(T):
        di.qpos[:7], di.qpos[7:] = rr[f], rq[f]
        di.qvel[:] = 0
        di.qacc[:] = 0
        mujoco.mj_inverse(mi, di)
        o["static_u"][f] = di.qfrc_inverse[[6 + j for j in UP]]
        Rt = di.xmat[geo.torso].reshape(3, 3)
        o["lean"][f] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        o["head_z"][f] = di.geom_xpos[geo.head][2]
        for k, s in enumerate(SIDES):
            dt_, ch, ct, nrm, rh = pair_dist(di, geo, geo.hand[s], geo.thigh[s])
            o["d_thigh"][f, k] = dt_
            o["d_shin"][f, k] = min(pair_dist(di, geo, geo.hand[s], geo.shin[s])[0], pair_dist(di, geo, geo.hand[s], geo.brace[s])[0])
            Rth = di.xmat[geo.thigh_body[s]].reshape(3, 3)
            pc = ct + nrm * mi.geom_size[geo.thigh[s]][0]
            o["c_thigh_loc"][f, k] = (pc - di.xpos[geo.thigh_body[s]]) @ Rth
            o["n_thigh"][f, k] = nrm
            Rh = di.xmat[geo.hand_body[s]].reshape(3, 3)
            o["hand_axis_ang"][f, k] = np.degrees(np.arccos(np.clip(-Rh[:, 2] @ -nrm, -1, 1)))
            o["elb_lat"][f, k] = ((di.xpos[geo.elbow_body[s]] - di.xpos[geo.sh_body[s]]) @ Rt)[1] * (1 if s == "left" else -1)
            o["hand_lat"][f, k] = ((di.xpos[geo.hand_body[s]] - di.xpos[geo.torso]) @ Rt)[1] * (1 if s == "left" else -1)
    return o


if __name__ == "__main__":
    N = len(np.load(f"{D}/cache/raw_{TAG}.npz")["frame"])
    lim = int(sys.argv[4]) if len(sys.argv) > 4 else N
    N = min(N, lim)
    cuts = np.linspace(0, N, NPROC + 1).astype(int)
    with Pool(NPROC) as p:
        parts = p.map(work, list(zip(cuts[:-1], cuts[1:])))
    out = {k: np.concatenate([pp_[k] for pp_ in parts]) for k in parts[0]}
    ref = ref_features()
    out.update({f"ref_{k}": v for k, v in ref.items()})
    np.savez(f"{D}/cache/mj_{TAG}.npz", cats=np.array(CATS), n=N, **out)
    print(f"{TAG}: saved {N} rows", flush=True)
