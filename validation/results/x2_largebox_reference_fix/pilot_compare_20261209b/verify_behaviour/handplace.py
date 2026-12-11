#!/usr/bin/env python3
"""Where GM plants its hands vs the reference hands (heading frame of the pelvis, origin = midpoint of the two ankle_roll links).
usage: python -B handplace.py DIR   (hsretargeting python)"""
import sys

import mujoco
import numpy as np

D = sys.argv[1]
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
DEF = np.zeros(29)
DEF[[0, 6]] = -0.312
DEF[[3, 9]] = 0.669
DEF[[4, 10]] = -0.363
DEF[[15, 22]] = 0.2
DEF[16], DEF[23] = 0.2, -0.2
DEF[[18, 25]] = -0.3
_r = np.load(f"{D}/cache/raw_GM.npz")
r = {k: _r[k] for k in ("pp", "pq", "qo", "eid", "frame", "kstep", "ref_root", "ref_q")}
_m = np.load(f"{D}/cache/mj_GM.npz")
mj = {k: _m[k] for k in ("lean", "fd")}
_b = np.load(f"{D}/cache/bias_GM.npz")
bz = {k: _b[k] for k in _b.files}
bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
G = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
pel, la, ra = B("pelvis"), B("left_ankle_roll_link"), B("right_ankle_roll_link")
hg = [G("left_hand_collision"), G("right_hand_collision")]
sh = [B("left_shoulder_roll_link"), B("right_shoulder_roll_link")]
el = [B("left_elbow_link"), B("right_elbow_link")]
wr = [B("left_wrist_roll_link"), B("right_wrist_roll_link")]


def feat():
    mujoco.mj_kinematics(m, d)
    fx = d.xmat[pel].reshape(3, 3)[:, 0].copy()
    fx[2] = 0
    fx /= np.linalg.norm(fx)
    fy = np.array([-fx[1], fx[0], 0])
    o = 0.5 * (d.xpos[la] + d.xpos[ra])
    out = []
    for k in range(2):
        p, Rg, sz = d.geom_xpos[hg[k]], d.geom_xmat[hg[k]].reshape(3, 3), m.geom_size[hg[k]]
        low = min((p + s * Rg[:, 2] * sz[1] for s in (-1, 1)), key=lambda e: e[2])
        v = low - o
        # elbow angle (deg between upper arm and forearm), arm extension = |shoulder - wrist|
        u, f_ = d.xpos[el[k]] - d.xpos[sh[k]], d.xpos[wr[k]] - d.xpos[el[k]]
        ang = np.degrees(np.arccos(np.clip(u @ f_ / np.linalg.norm(u) / np.linalg.norm(f_), -1, 1)))
        out += [v @ fx, v @ fy * (1 if k == 0 else -1), ang, np.linalg.norm(d.xpos[wr[k]] - d.xpos[sh[k]])]
    return out


n = len(mj["lean"])
fr, ks = r["frame"][:n], r["kstep"][:n]
hc = mj["fd"][:, 0, :] < 0.005
for s, (a, b) in (("hold1", (30, 60)), ("hold2", (255, 285))):
    idx = np.flatnonzero((ks >= 30) & (fr >= a) & (fr < b) & hc.all(1))
    idx = np.random.default_rng(0).choice(idx, min(4000, len(idx)), replace=False)
    F = []
    for i in idx:
        bb = bz["bias"][bmap[int(r["eid"][i])]]
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = r["pp"][i], r["pq"][i], r["qo"][i] + DEF + bb
        F.append(feat())
    F = np.array(F)
    R_ = []
    for f in range(a, b):
        d.qpos[:7], d.qpos[7:] = r["ref_root"][f], r["ref_q"][f]
        R_.append(feat())
    R_ = np.array(R_)
    def p(x):
        return "/".join(f"{v:.1f}" for v in np.percentile(x, (10, 50, 90)))
    print(f"== {s} (GM rows with both hands planted, n {len(idx)}; ref frames {a}-{b-1})")
    for k, side in enumerate(("L", "R")):
        c = 4 * k
        print(f"  {side} hand lowest point vs feet midpoint: forward cm GM {p(100*F[:, c])} ref p50 {100*np.median(R_[:, c]):.1f}; "
              f"outward cm GM {p(100*F[:, c+1])} ref {100*np.median(R_[:, c+1]):.1f}; elbow bend deg GM {p(F[:, c+2])} ref {np.median(R_[:, c+2]):.1f}; "
              f"shoulder-wrist distance cm GM {p(100*F[:, c+3])} ref {100*np.median(R_[:, c+3]):.1f}")
