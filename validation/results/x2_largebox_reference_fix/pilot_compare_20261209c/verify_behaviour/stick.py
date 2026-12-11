#!/usr/bin/env python3
"""Sagittal and frontal stick figures (lengths / leg length L, origin = midpoint of the ankle-roll origins, heading frame from the
feet) of the representative HP, GM and G1-teacher rows (closest to the 4-frame window medians of lean, pelvis z, waist, hand z)
and both references at the same frame; plus knee spread (lateral knee-origin separation / L) by segment.
usage: python -B stick.py DIR   (hsretargeting python) -> stick_side_front.png, out_stick.txt"""
import sys

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = sys.argv[1]
C = f"{D}/cache"
R = "/home/cai/holosoma/src/holosoma/holosoma/data/robots"
LEG = {"x2": 0.675, "g1": 0.689}
HAND = {"x2": "wrist_roll_link", "g1": "wrist_yaw_link"}
SEG = {"hold1": (30, 60), "rise1": (60, 105), "hold2": (255, 285), "rise2": (285, 325)}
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


def load_rows(tag, rb):
    z = np.load(f"{C}/raw_{tag}.npz")
    mj = np.load(f"{C}/mj_{tag}.npz")
    po = np.load(f"{C}/post_{tag}.npz")
    n = len(mj["lean"])
    o = {k: z[k][:n] for k in ("Rt", "pt", "bp", "bo", "frame", "kstep")}
    o["lean"], o["pelz"], o["handz"] = mj["lean"], po["pelz"], po["handz"]
    o["waist"] = np.degrees(mj["q"][:, 13 if rb == "x2" else 14])
    o["ref_q"], o["ref_root"] = z["ref_q"], z["ref_root"]
    return o


def world(o, i, rb):
    Rt, pt = o["Rt"][i].astype(np.float64), o["pt"][i].astype(np.float64)
    P = pt + (Rt @ o["bp"][i].reshape(14, 3).astype(np.float64).T).T
    Rf = Rt @ six(o["bo"][i].reshape(14, 6)[3].astype(np.float64))
    return P, Rf


def frame_of(P, Rf, rb):
    h = Rf[:, 0].copy()
    h[2] = 0
    h /= np.linalg.norm(h)
    y = np.array([-h[1], h[0], 0])
    o = 0.5 * (P[3] + P[6])
    o[2] = 0
    V = P - o
    return np.stack([V @ h, V @ y, V[:, 2]], 1) / LEG[rb]


def ref_pose(o, f, rb):
    spec = mujoco.MjSpec.from_file(f"{R}/{'x2/x2_ultra_29dof' if rb == 'x2' else 'g1/g1_29dof'}.xml")
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[:7], d.qpos[7:] = o["ref_root"][f], o["ref_q"][f]
    mujoco.mj_kinematics(m, d)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in track(rb)]
    return d.xpos[ids].copy(), d.xmat[ids[3]].reshape(3, 3).copy()


def pick(o, lo, hi):
    idx = np.flatnonzero((o["kstep"] >= 30) & (o["frame"] >= lo) & (o["frame"] < hi))
    cost = np.zeros(len(idx))
    for k, s in (("lean", 4.0), ("pelz", 0.03), ("waist", 3.0), ("handz", 0.03)):
        cost += np.abs(o[k][idx] - np.median(o[k][idx])) / s
    return idx[np.argmin(cost)]


HP, GM, G1 = load_rows("HP", "x2"), load_rows("GM", "x2"), load_rows("G1", "g1")
# knee spread
say("knee spread = lateral separation of the knee origins / L (heading frame), p50 of settled rows; refs mean over the segment")
refs = {}
for s, (a, b) in SEG.items():
    vals = []
    for lab, o, rb in (("HP", HP, "x2"), ("GM", GM, "x2"), ("G1", G1, "g1")):
        idx = np.flatnonzero((o["kstep"] >= 30) & (o["frame"] >= a) & (o["frame"] < b))
        idx = idx[:: max(1, len(idx) // 3000)]
        ks, ws = [], []
        for i in idx:
            P, Rf = world(o, i, rb)
            F = frame_of(P, Rf, rb)
            ks.append(F[2, 1] - F[5, 1])
            ws.append(F[3, 1] - F[6, 1])
        vals.append(f"{lab} {np.median(ks):.2f} (feet {np.median(ws):.2f})")
    for lab, o, rb in (("Xref", HP, "x2"), ("G1ref", G1, "g1")):
        ks = []
        for f in range(a, b, 3):
            P, Rf = ref_pose(o, f, rb)
            F = frame_of(P, Rf, rb)
            ks.append(F[2, 1] - F[5, 1])
        vals.append(f"{lab} {np.mean(ks):.2f}")
    say(f"   {s}: " + ", ".join(vals))

wins = [("hold1", 43, 47), ("rise1", 68, 72), ("hold2", 268, 272), ("rise2", 296, 300)]
fig, axs = plt.subplots(2, 4, figsize=(18, 9))
CH = [(3, 2), (2, 1), (1, 0), (0, 4), (4, 5), (5, 6), (0, 7), (8, 9), (9, 10), (11, 12), (12, 13), (8, 11)]
for c, (lab, lo, hi) in enumerate(wins):
    items = []
    for nm, o, rb, col, ls in (("HP teacher", HP, "x2", "#c0392b", "-"), ("GM teacher", GM, "x2", "#e67e22", ":"), ("G1 teacher", G1, "g1", "#27ae60", "-")):
        i = pick(o, lo, hi)
        P, Rf = world(o, i, rb)
        items.append((f"{nm} f{int(o['frame'][i])} lean {o['lean'][i]:.0f}", frame_of(P, Rf, rb), col, ls))
    f = (lo + hi) // 2
    for nm, o, rb, col in (("X2 ref", HP, "x2", "#2c3e50"), ("G1 ref", G1, "g1", "#16a085")):
        P, Rf = ref_pose(o, f, rb)
        items.append((f"{nm} f{f}", frame_of(P, Rf, rb), col, "--"))
    for row, (ax_i, ax_j) in enumerate(((0, 2), (1, 2))):
        ax = axs[row, c]
        for nm, F, col, ls in items:
            F2 = F.copy()
            # torso point: shoulder midpoint for the trunk line
            for a_, b_ in CH:
                pa, pb = F2[a_], F2[b_]
                if (a_, b_) == (0, 7):
                    pb = 0.5 * (F2[8] + F2[11])
                ax.plot([pa[ax_i], pb[ax_i]], [pa[ax_j], pb[ax_j]], color=col, ls=ls, lw=2)
            ax.plot([], [], color=col, ls=ls, lw=2, label=nm)
            ax.scatter(F2[[10, 13], ax_i], F2[[10, 13], ax_j], color=col, s=30, zorder=5)
        ax.axhline(0, color="grey", lw=1)
        ax.set_aspect("equal")
        ax.set_xlim(-0.7, 0.9) if row == 0 else ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.05, 1.75)
        ax.set_title(f"{lab} {'side (x = forward)' if row == 0 else 'front (y = left)'}", fontsize=10)
        if row == 0:
            ax.legend(fontsize=7, loc="upper left")
fig.suptitle("Stick figures / leg length L (dots = hands); ankle midpoint at the origin", fontsize=11)
fig.tight_layout()
fig.savefig(f"{D}/stick_side_front.png", dpi=80)
open(f"{D}/out_stick.txt", "w").write("\n".join(OUT) + "\n")
