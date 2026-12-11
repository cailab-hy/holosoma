#!/usr/bin/env python3
"""(1) Posture per frame in the two stoops: HP vs the X2 reference, the G1 teacher, the G1 reference (and GM).

usage: python -B posture.py DIR   (hsretargeting python)  -> out_posture.txt, cache/post_<TAG>.npz
Features (late 40 % rows, settled = >= 30 steps since reset):
  lean            torso z-axis vs vertical (deg)
  pelz/L          pelvis origin height / leg length (hip pitch -> sole: X2 67.5 cm, G1 68.9 cm)
  handz/L         lowest point of the lower hand capsule / L
  knee, hip       knee joint angle (flexion +) and hip pitch joint (flexion -), mean of L/R (deg)
  waist           waist pitch joint (deg, forward +)
  sagittal segment angles in the heading frame (feet x-axes, projected), positive = distal end ahead:
     trunk  pelvis -> shoulder-roll midpoint, from the upward vertical
     thigh  hip-roll -> knee origin, from the downward vertical
     shank  knee -> ankle-roll origin, from the downward vertical
     uarm   shoulder-roll -> elbow, from the downward vertical (mean L/R)
     farm   elbow -> wrist, from the downward vertical (mean L/R)
  hand-knee       (hand low point z - knee origin z) / L, and hand forward of the knee / L (mean of L/R)
"""
import sys

import mujoco
import numpy as np

D = sys.argv[1]
C = f"{D}/cache"
REPO = "/home/cai/holosoma"
LEG = {"x2": 0.675, "g1": 0.689}
XML = {"x2": f"{REPO}/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml", "g1": f"{REPO}/src/holosoma/holosoma/data/robots/g1/g1_29dof.xml"}
HAND = {"x2": "wrist_roll_link", "g1": "wrist_yaw_link"}
HCAP = {"x2": (np.array([0, 0, -0.08]), np.array([0, 0, -0.14]), 0.044), "g1": (np.array([0.05, 0, 0]), np.array([0.10, 0, 0]), 0.05)}
WPI = {"x2": 13, "g1": 14}
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "desc2": (210, 255), "hold2": (255, 285), "rise2": (285, 325)}
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def track(rb):
    h = HAND[rb]
    return ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            f"left_{h}", "right_shoulder_roll_link", "right_elbow_link", f"right_{h}"]


def six(x):
    m = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1 = m[..., 0] / np.linalg.norm(m[..., 0], axis=-1, keepdims=True)
    c2 = m[..., 1] - (c1 * m[..., 1]).sum(-1, keepdims=True) * c1
    c2 /= np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


def features(P, Rfeet, Rt, hz, q, rb):
    """P (n, 14, 3) world body origins, Rfeet (n, 2, 3, 3) ankle-roll world rotations, Rt (n, 3, 3) torso rotation,
    hz (n, 2) lowest hand point, q (n, 29) joints."""
    L = LEG[rb]
    h = Rfeet[:, :, :, 0].mean(1)
    h[:, 2] = 0
    h /= np.linalg.norm(h, axis=1, keepdims=True)

    def ang(a, b, up=False):
        v = P[:, b] - P[:, a]
        f = (v * h).sum(1)
        return np.degrees(np.arctan2(f, v[:, 2] if up else -v[:, 2]))

    sh = 0.5 * (P[:, 8] + P[:, 11])
    vt = sh - P[:, 0]
    trunk = np.degrees(np.arctan2((vt * h).sum(1), vt[:, 2]))
    o = dict(
        lean=np.degrees(np.arccos(np.clip(Rt[:, 2, 2], -1, 1))),
        pelz=P[:, 0, 2] / L,
        handz=hz.min(1) / L,
        knee=np.degrees(q[:, [3, 9]].mean(1)),
        hip=np.degrees(q[:, [0, 6]].mean(1)),
        waist=np.degrees(q[:, WPI[rb]]),
        trunk=trunk,
        thigh=0.5 * (ang(1, 2) + ang(4, 5)),
        shank=0.5 * (ang(2, 3) + ang(5, 6)),
        uarm=0.5 * (ang(8, 9) + ang(11, 12)),
        farm=0.5 * (ang(9, 10) + ang(12, 13)),
        hk_z=0.5 * ((hz[:, 0] - P[:, 2, 2]) + (hz[:, 1] - P[:, 5, 2])) / L,
        hk_x=0.5 * (((P[:, 10] - P[:, 2]) * h).sum(1) + ((P[:, 13] - P[:, 5]) * h).sum(1)) / L,
        sh_z=sh[:, 2] / L,
    )
    return o


def from_raw(tag, rb):
    z = np.load(f"{C}/raw_{tag}.npz")
    mj = np.load(f"{C}/mj_{tag}.npz")
    n = len(mj["lean"])
    Rt, pt, bp, bo = (z[k][:n].astype(np.float64) for k in ("Rt", "pt", "bp", "bo"))
    P = pt[:, None, :] + np.einsum("nij,nkj->nki", Rt, bp.reshape(n, 14, 3))
    tr = track(rb)
    Rf = np.stack([Rt @ six(bo.reshape(n, 14, 6)[:, tr.index(f"{s}_ankle_roll_link")]) for s in ("left", "right")], 1)
    f = features(P, Rf, Rt, z["hz"][:n].astype(np.float64), mj["q"].astype(np.float64), rb)
    f["frame"], f["kstep"], f["eid"] = z["frame"][:n].astype(int), z["kstep"][:n], z["eid"][:n]
    f["lean_mj"] = mj["lean"]
    return f, z["ref_q"], z["ref_root"]


def from_ref(rb, ref_q, ref_root):
    spec = mujoco.MjSpec.from_file(XML[rb])
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    d = mujoco.MjData(m)
    tr = track(rb)
    bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in tr]
    e0, e1, rh = HCAP[rb]
    T = len(ref_q)
    P = np.zeros((T, 14, 3))
    Rf = np.zeros((T, 2, 3, 3))
    Rt = np.zeros((T, 3, 3))
    hz = np.zeros((T, 2))
    for f in range(T):
        d.qpos[:7], d.qpos[7:] = ref_root[f], ref_q[f]
        mujoco.mj_kinematics(m, d)
        P[f] = d.xpos[bid]
        Rt[f] = d.xmat[bid[7]].reshape(3, 3)
        for k, s in enumerate(("left", "right")):
            Rf[f, k] = d.xmat[bid[tr.index(f"{s}_ankle_roll_link")]].reshape(3, 3)
            hb = bid[tr.index(f"{s}_{HAND[rb]}")]
            Rb = d.xmat[hb].reshape(3, 3)
            hz[f, k] = min(d.xpos[hb][2] + Rb[2] @ e for e in (e0, e1)) - rh
    return features(P, Rf, Rt, hz, ref_q.astype(np.float64), rb)


HP, rq, rr = from_raw("HP", "x2")
RX = from_ref("x2", rq, rr)
GM, _, _ = from_raw("GM", "x2")
G1, gq, gr = from_raw("G1", "g1")
RG = from_ref("g1", gq, gr)
np.savez(f"{C}/post_HP.npz", **HP)
np.savez(f"{C}/post_G1.npz", **G1)
np.savez(f"{C}/post_GM.npz", **GM)
np.savez(f"{C}/post_refs.npz", **{f"x2_{k}": v for k, v in RX.items()}, **{f"g1_{k}": v for k, v in RG.items()})
say(f"rows (late 40 %): HP {len(HP['frame'])}, GM {len(GM['frame'])}, G1 {len(G1['frame'])}")
say(f"check: lean from critic-obs torso pose vs MuJoCo state lean |diff| p99 HP {np.percentile(np.abs(HP['lean'] - HP['lean_mj']), 99):.3f}, "
    f"G1 {np.percentile(np.abs(G1['lean'] - G1['lean_mj']), 99):.3f} deg")
FEAT = [("lean", "{:4.0f}"), ("pelz", "{:4.2f}"), ("handz", "{:4.2f}"), ("knee", "{:4.0f}"), ("hip", "{:4.0f}"), ("waist", "{:4.0f}"),
        ("trunk", "{:4.0f}"), ("thigh", "{:4.0f}"), ("shank", "{:4.0f}"), ("uarm", "{:4.0f}"), ("farm", "{:4.0f}"), ("hk_z", "{:5.2f}"),
        ("hk_x", "{:5.2f}")]


def med(F, key, m):
    return np.median(F[key][m]) if m.sum() else np.nan


say("\n== per 5-frame bin, p50 of settled rows: HP | X2 ref | G1 teacher | G1 ref | GM   (lengths / leg length L; angles deg)")
for key, fmt in FEAT:
    say(f"-- {key}")
    say("   bins     " + " | ".join(f"{x:>5s}" for x in ("HP", "Xref", "G1", "G1ref", "GM")) + " | HP-G1  HP-Xref  G1-G1ref")
    for a in list(range(0, 105, 5)) + list(range(210, 325, 5)):
        vals = []
        for F in (HP, None, G1, None, GM):
            pass
        mh = (HP["kstep"] >= 30) & (HP["frame"] >= a) & (HP["frame"] < a + 5)
        mg = (G1["kstep"] >= 30) & (G1["frame"] >= a) & (G1["frame"] < a + 5)
        mm = (GM["kstep"] >= 30) & (GM["frame"] >= a) & (GM["frame"] < a + 5)
        v = [med(HP, key, mh), RX[key][a:a + 5].mean(), med(G1, key, mg), RG[key][a:a + 5].mean(), med(GM, key, mm)]
        say(f"   {a:3d}-{a+4:3d}  " + " | ".join(fmt.format(x).rjust(5) for x in v) + f" | {fmt.format(v[0]-v[2]).rjust(5)}  "
            f"{fmt.format(v[0]-v[1]).rjust(6)}  {fmt.format(v[2]-v[3]).rjust(6)}")

say("\n== per segment: p50 (p10-p90) of settled rows; refs: mean over the segment frames")
for s, (a, b) in SEG.items():
    say(f"-- {s} frames {a}-{b-1}")
    for key, fmt in FEAT:
        line = f"   {key:6s}"
        for lab, F in (("HP", HP), ("G1", G1), ("GM", GM)):
            m = (F["kstep"] >= 30) & (F["frame"] >= a) & (F["frame"] < b)
            p = np.percentile(F[key][m], [10, 50, 90])
            line += f" | {lab} {fmt.format(p[1]).strip()} ({fmt.format(p[0]).strip()}..{fmt.format(p[2]).strip()})"
        line += f" | Xref {fmt.format(RX[key][a:b].mean()).strip()} | G1ref {fmt.format(RG[key][a:b].mean()).strip()}"
        say(line)

say("\n== similarity: mean over 5-frame bins of |p50 difference| per segment (deg for angles, L for lengths)")
pairs = [("HP-G1", HP, None, G1, None), ("GM-G1", GM, None, G1, None), ("HP-Xref", HP, None, None, RX), ("G1-G1ref", G1, None, None, RG),
         ("Xref-G1ref", None, RX, None, RG)]
for key, fmt in FEAT:
    line = f"   {key:6s}"
    for s, (a, b) in SEG.items():
        parts = []
        for lab, A, Ar, B_, Br in pairs:
            ds = []
            for x in range(a, b, 5):
                def val(F, Fr):
                    if F is not None:
                        m = (F["kstep"] >= 30) & (F["frame"] >= x) & (F["frame"] < x + 5)
                        return med(F, key, m)
                    return Fr[key][x:x + 5].mean()
                ds.append(abs(val(A, Ar) - val(B_, Br)))
            parts.append(fmt.format(np.nanmean(ds)).strip())
        line += f" | {s}: " + "/".join(parts)
    say(line)
say("   (order per segment: HP-G1 / GM-G1 / HP-Xref / G1-G1ref / Xref-G1ref)")
open(f"{D}/out_posture.txt", "w").write("\n".join(OUT) + "\n")
