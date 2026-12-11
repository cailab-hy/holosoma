#!/usr/bin/env python3
"""Stage B2 (hsretargeting python, mujoco): per-row geometry, floor / self contacts, CoM support margin, waist torques,
hand-floor force estimate, and post-step body velocities for the reward rebuild.

usage: python -B mjfeat.py RAWTAG ROBOT MODE DIR [NPROC] [LIMIT]
   RAWTAG: cache/raw_<RAWTAG>.npz;  ROBOT x2 | g1;  MODE full (bias-fitted joints, torques, ID, hand force) | lite
State per row: pelvis pose (stage A), joints q = obs + default + b_episode (bias_<RAWTAG>.npz in full mode, else b = 0).
Floor: plane z = 0 (foot capsules sit at z = 0 +- 1 mm in the data). Distances: mj_geomDistance(geom, floor) for every
  non-foot collision geom of the training MJCF (capsules = the URDF cylinders IsaacSim turns into capsules).
Torques (full): commanded PD torque, mean over the 4 substeps (q, qd interpolated between the pre- and post-step state),
  clipped at the effort limit (waist pitch / roll 48 Nm as in the GM and W48 runs).
Static load: mj_inverse, qvel = qacc = 0, contacts off. Interval ID: mid state, mean velocity, (v1 - v0) / 0.02.
Hand-floor force: tau_ID,u - tau_cmd,u = sum_h J_h,u^T f_h over the 17 upper-body dofs (waist 3 + arms 14), hands
  within 10 mm of the floor, contact point = lowest point of the hand capsule, normal +z; weighted LSQ and NNLS on a
  friction pyramid (mu 1); waist-pitch equation dropped when the waist is at its stop.
Velocities (post-step state, frame f+1): 14 tracked bodies, world linear velocity of the body frame origin and of the
  body COM, world angular velocity.
"""
import re
import sys
from multiprocessing import Pool

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

RAWTAG, ROBOT, MODE, D = sys.argv[1:5]
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 12
DT, T = 0.02, 325
R = "/home/cai/holosoma/src/holosoma/holosoma/data/robots"
if ROBOT == "x2":
    XML = f"{R}/x2/x2_ultra_29dof.xml"
    HAND = "wrist_roll_link"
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
           "waist_pitch": 48, "waist_roll": 48, "shoulder_pitch": 36, "shoulder_roll": 36, "shoulder_yaw": 24, "elbow": 24,
           "wrist_yaw": 24, "wrist_pitch": 2.2, "wrist_roll": 2.2}
    WPI = 13
    STOP = 0.305
else:
    XML = f"{R}/g1/g1_29dof.xml"
    HAND = "wrist_yaw_link"
    NAMES = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
             "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
             "waist_yaw", "waist_roll", "waist_pitch",
             "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
             "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
    DEFAULT = np.zeros(29)
    DEFAULT[[0, 6]] = -0.312
    DEFAULT[[3, 9]] = 0.669
    DEFAULT[[4, 10]] = -0.363
    DEFAULT[[15, 22]] = 0.2
    DEFAULT[16], DEFAULT[23] = 0.2, -0.2
    DEFAULT[[18, 25]] = 0.6
    KPT = {'hip_yaw': 40.179238471, 'hip_roll': 99.098427777, 'hip_pitch': 40.179238471, 'knee': 99.098427777, 'ankle_pitch': 28.501246196,
           'ankle_roll': 28.501246196, 'waist_yaw': 40.179238471, 'waist_roll': 28.501246196, 'waist_pitch': 28.501246196,
           'shoulder_pitch': 14.250623098, 'shoulder_roll': 14.250623098, 'shoulder_yaw': 14.250623098, 'elbow': 14.250623098,
           'wrist_roll': 14.250623098, 'wrist_pitch': 16.778327481, 'wrist_yaw': 16.778327481}
    KDT = {'hip_yaw': 2.557889765, 'hip_roll': 6.308801854, 'hip_pitch': 2.557889765, 'knee': 6.308801854, 'ankle_pitch': 1.814445687,
           'ankle_roll': 1.814445687, 'waist_yaw': 2.557889765, 'waist_roll': 1.814445687, 'waist_pitch': 1.814445687,
           'shoulder_pitch': 0.907222843, 'shoulder_roll': 0.907222843, 'shoulder_yaw': 0.907222843, 'elbow': 0.907222843,
           'wrist_roll': 0.907222843, 'wrist_pitch': 1.068141502, 'wrist_yaw': 1.068141502}
    EFT = {"hip_pitch": 88, "hip_roll": 139, "hip_yaw": 88, "knee": 139, "ankle_pitch": 50, "ankle_roll": 50, "waist_yaw": 88,
           "waist_roll": 50, "waist_pitch": 50, "shoulder_pitch": 25, "shoulder_roll": 25, "shoulder_yaw": 25, "elbow": 25,
           "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5}
    WPI = 14
    STOP = 0.51
TRACK = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
         "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
         f"left_{HAND}", "right_shoulder_roll_link", "right_elbow_link", f"right_{HAND}"]
jt = lambda n: n.replace("left_", "").replace("right_", "")  # noqa: E731
KP = np.array([KPT[jt(n)] for n in NAMES])
KD = np.array([KDT[jt(n)] for n in NAMES])
EFF = np.array([float(EFT[jt(n)]) for n in NAMES])
UP = list(range(12, 29))
SIG0 = np.array([2.0 if NAMES[j].startswith("waist") else 1.0 if "shoulder_p" in NAMES[j] or "shoulder_r" in NAMES[j]
                 else 0.15 if ("wrist_pitch" in NAMES[j] or "wrist_roll" in NAMES[j]) else 0.5 for j in UP])
SIDES = ("left", "right")
FCATS = ["hand", "forearm", "upperarm", "knee_shin", "thigh_hip", "pelvis", "torso", "head"]
CATS = ["hand-ownthigh", "hand-ownshin", "hand-hip", "hand-otherleg", "forearm-leg", "upperarm-leg", "arm-trunk",
        "arm-arm", "leg-leg", "head-any", "trunk-leg", "other", "structural"]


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


def fcat(n):
    if "hand" in n:
        return "hand"
    if "elbow" in n or "wrist_pitch" in n:
        return "forearm"
    if "shoulder" in n:
        return "upperarm"
    if "shin" in n or "brace" in n:
        return "knee_shin"
    if "thigh" in n or "hip" in n:
        return "thigh_hip"
    if "pelvis" in n:
        return "pelvis"
    if "torso" in n:
        return "torso"
    if "head" in n:
        return "head"
    return None


def scat(n):
    if n == "floor":
        return ("floor", "")
    s = n.split("_")[0]
    for key, c in (("hand", "hand"), ("elbow", "forearm"), ("wrist_pitch", "forearm"), ("shoulder", "upperarm"), ("thigh", "thigh"),
                   ("shin", "shin"), ("brace", "shin"), ("hip_collision", "hip"), ("foot", "foot")):
        if key in n:
            return (c, s)
    if n.startswith("torso") or n.startswith("pelvis") or n.startswith("head"):
        return (n.split("_")[0], "")
    return ("other", "")


def classify(ca, cb):
    (a, sa), (b, sb) = ca, cb
    if a == "floor" or b == "floor":
        return None
    LEGC, ARMC = ("thigh", "shin", "hip", "foot"), ("hand", "forearm", "upperarm")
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
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, pq)
    return np.r_[Rm.reshape(3, 3) @ v, w, qd]


def hull_margin(pts, p):
    h = ConvexHull(pts)
    return -np.max(h.equations[:, :2] @ p + h.equations[:, 2])


def work(args):
    lo, hi = args
    z = np.load(f"{D}/cache/raw_{RAWTAG}.npz")
    sl = slice(lo, hi)
    n = hi - lo
    eid = z["eid"][sl]
    if MODE == "full":
        bz = np.load(f"{D}/cache/bias_{RAWTAG}.npz")
        bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
        b = bz["bias"][[bmap[e] for e in eid.tolist()]]
    else:
        b = np.zeros((n, 29))
    frame = z["frame"][sl].astype(int)
    qo, nqo = z["qo"][sl].astype(np.float64), z["nqo"][sl].astype(np.float64)
    q, nq = qo + DEFAULT + b, nqo + DEFAULT + b
    qd, nqd = z["qd"][sl].astype(np.float64), z["nqd"][sl].astype(np.float64)
    act = z["act"][sl].astype(np.float64)
    pp, pq, npp, npq = (z[k][sl].astype(np.float64) for k in ("pp", "pq", "npp", "npq"))
    w, v, nw, nv = (z[k][sl].astype(np.float64) for k in ("w", "v", "nw", "nv"))
    nxt_ok = z["same_next"][sl] | (z["dones"][sl] > 0)
    mi, mc = build(False), build(True)
    di, dc = mujoco.MjData(mi), mujoco.MjData(mc)
    G = lambda n_: mujoco.mj_name2id(mi, mujoco.mjtObj.mjOBJ_GEOM, n_)  # noqa: E731
    Bd = lambda n_: mujoco.mj_name2id(mi, mujoco.mjtObj.mjOBJ_BODY, n_)  # noqa: E731
    floor = G("floor")
    hand_g = {s: G(f"{s}_hand_collision") for s in SIDES}
    hand_b = {s: Bd(f"{s}_{HAND}") for s in SIDES}
    torso, pel = Bd("torso_link"), Bd("pelvis")
    trb = [Bd(x) for x in TRACK]
    feet = [g for g in range(mi.ngeom) if re.search(r"_foot\d_collision", mujoco.mj_id2name(mi, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    fgeoms = []
    for g in range(mi.ngeom):
        nm = mujoco.mj_id2name(mi, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if g == floor or g in feet or not (mi.geom_contype[g] or mi.geom_conaffinity[g]):
            continue
        c = fcat(nm)
        if c is None:
            continue
        side = 0 if nm.startswith("left") else 1 if nm.startswith("right") else 0
        fgeoms.append((g, FCATS.index(c), side))
    scats = {g: scat(mujoco.mj_id2name(mc, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in range(mc.ngeom)}
    o = {k: np.full((n,) + s, np.nan, np.float32) for k, s in (
        ("lean", ()), ("fd", (len(FCATS), 2)), ("hullF", ()), ("hullFH", ()), ("com_fwd", ()), ("static_u", (17,)),
        ("vlin_o", (14, 3)), ("vlin_c", (14, 3)), ("vang", (14, 3)), ("sc_min", (len(CATS),)), ("id_u", (17,)),
        ("f_lsq", (2, 3)), ("f_nnls", (2, 3)), ("res0", ()), ("res_lsq", ()), ("res_nnls", ()), ("lever", (2,)),
        ("id_valid", ()), ("shz", (2,)), ("hand_pt", (2, 3)))}
    jacp = np.zeros((3, mi.nv))
    ft = np.zeros(6)
    vel = np.zeros(6)
    full = MODE == "full"
    if full:
        tau_m = np.zeros((n, 29))
        for k in range(4):
            u = k / 4
            tau_m += np.clip(KP * (act - (qo + u * (nqo - qo))) - KD * (qd + u * (nqd - qd)), -EFF, EFF)
        tau_m /= 4
        raw0 = KP * (act - qo) - KD * qd
    for i in range(n):
        di.qpos[:3], di.qpos[3:7], di.qpos[7:] = pp[i], pq[i], q[i]
        di.qvel[:] = 0
        di.qacc[:] = 0
        mujoco.mj_inverse(mi, di)
        o["static_u"][i] = di.qfrc_inverse[[6 + j for j in UP]]
        Rt = di.xmat[torso].reshape(3, 3)
        o["lean"][i] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        fdm = np.full((len(FCATS), 2), 1.0)
        for g, c, s in fgeoms:
            dd = mujoco.mj_geomDistance(mi, di, g, floor, 0.3, None)
            fdm[c, s] = min(fdm[c, s], dd)
        o["fd"][i] = fdm
        # CoM vs support hull: feet only; feet + hands within 5 mm of the floor
        pts = []
        for g in feet:
            p, Rg, sz = di.geom_xpos[g], di.geom_xmat[g].reshape(3, 3), mi.geom_size[g]
            for sgn in (-1, 1):
                pts.append((p + sgn * Rg[:, 2] * sz[1])[:2])
        pts = np.array(pts)
        com = di.subtree_com[pel][:2].copy()
        o["hullF"][i] = hull_margin(pts, com)
        fx = di.xmat[pel].reshape(3, 3)[:, 0].copy()
        fx[2] = 0
        fx /= np.linalg.norm(fx)
        o["com_fwd"][i] = com @ fx[:2] - (pts @ fx[:2]).max()  # > 0: CoM ahead of the toe line
        hp = []
        for k, s in enumerate(SIDES):
            g = hand_g[s]
            p, Rg, sz = di.geom_xpos[g], di.geom_xmat[g].reshape(3, 3), mi.geom_size[g]
            ends = [p + sgn * Rg[:, 2] * sz[1] for sgn in (-1, 1)]
            low = min(ends, key=lambda e: e[2])
            o["hand_pt"][i, k] = low - np.array([0, 0, sz[0]])
            o["shz"][i, k] = di.xpos[Bd(f"{s}_shoulder_roll_link")][2]
            if fdm[0, k] < 0.005:
                hp += [e[:2] for e in ends]
        o["hullFH"][i] = hull_margin(np.vstack([pts] + ([np.array(hp)] if hp else [])), com)
        if full:
            dc.qpos[:] = di.qpos
            mujoco.mj_kinematics(mc, dc)
            mujoco.mj_collision(mc, dc)
            scm = np.full(len(CATS), np.nan)
            for c in range(dc.ncon):
                con = dc.contact[c]
                cat = classify(scats[con.geom1], scats[con.geom2])
                if cat is None or con.dist >= 0.005:
                    continue
                ci = CATS.index(cat)
                scm[ci] = con.dist if np.isnan(scm[ci]) else min(scm[ci], con.dist)
            o["sc_min"][i] = scm
            if nxt_ok[i] and frame[i] + 1 < T:
                o["id_valid"][i] = 1
                act_sides = [k for k in (0, 1) if fdm[0, k] < 0.010]
                Js = []
                for k in act_sides:
                    mujoco.mj_jac(mi, di, jacp, None, o["hand_pt"][i, k].astype(np.float64), hand_b[SIDES[k]])
                    Js.append(jacp[:, [6 + j for j in UP]].copy())
                    o["lever"][i, k] = jacp[2, 6 + WPI]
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
                if q[i, WPI] >= STOP:
                    keep[UP.index(WPI)] = False
                wgt = keep / sig
                o["res0"][i] = np.sqrt(np.mean((gap * wgt)[keep] ** 2))
                if Js:
                    A = np.hstack([J.T for J in Js])
                    Aw, gw = A * wgt[:, None], gap * wgt
                    fl = np.linalg.lstsq(Aw[keep], gw[keep], rcond=None)[0]
                    o["res_lsq"][i] = np.sqrt(np.mean((gw - Aw @ fl)[keep] ** 2))
                    nrm = np.array([0, 0, 1.0])
                    t1, t2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
                    cols, E = [], []
                    for kk in range(len(Js)):
                        for e in (nrm + t1, nrm - t1, nrm + t2, nrm - t2):
                            E.append((kk, e))
                            cols.append(Aw[:, 3 * kk:3 * kk + 3] @ e)
                    lam, _ = nnls(np.array(cols).T[keep], gw[keep])
                    fn = np.zeros((len(Js), 3))
                    for (kk, e), l_ in zip(E, lam):
                        fn[kk] += l_ * e
                    o["res_nnls"][i] = np.sqrt(np.mean((gw - sum(Aw[:, 3 * kk:3 * kk + 3] @ fn[kk] for kk in range(len(Js))))[keep] ** 2))
                    for kk, k in enumerate(act_sides):
                        o["f_lsq"][i, k] = fl[3 * kk:3 * kk + 3]
                        o["f_nnls"][i, k] = fn[kk]
        # post-step body velocities (reward rebuild)
        di.qpos[:3], di.qpos[3:7], di.qpos[7:] = npp[i], npq[i], nq[i]
        di.qvel[:] = qvel_of(npq[i], nv[i], nw[i], nqd[i])
        mujoco.mj_kinematics(mi, di)
        mujoco.mj_comPos(mi, di)
        mujoco.mj_comVel(mi, di)
        for k, bb in enumerate(trb):
            mujoco.mj_objectVelocity(mi, di, mujoco.mjtObj.mjOBJ_XBODY, bb, vel, 0)
            o["vang"][i, k], o["vlin_o"][i, k] = vel[:3], vel[3:]
            mujoco.mj_objectVelocity(mi, di, mujoco.mjtObj.mjOBJ_BODY, bb, ft, 0)
            o["vlin_c"][i, k] = ft[3:]
    if full:
        o["tau_m"] = tau_m.astype(np.float32)
        o["raw0"] = raw0.astype(np.float32)
    o["q"] = q.astype(np.float32)
    o["nq"] = nq.astype(np.float32)
    return o


if __name__ == "__main__":
    N = len(np.load(f"{D}/cache/raw_{RAWTAG}.npz")["frame"])
    lim = int(sys.argv[6]) if len(sys.argv) > 6 else N
    N = min(N, lim)
    cuts = np.linspace(0, N, 4 * NPROC + 1).astype(int)
    with Pool(NPROC) as p:
        parts = p.map(work, list(zip(cuts[:-1], cuts[1:])))
    out = {k: np.concatenate([pp_[k] for pp_ in parts]) for k in parts[0]}
    np.savez(f"{D}/cache/mj_{RAWTAG}.npz", fcats=np.array(FCATS), cats=np.array(CATS), n=N, **out)
    print(f"{RAWTAG}: saved {N} rows", flush=True)
