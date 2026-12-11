#!/usr/bin/env python3
"""Single-support balance of a reference clip: where is the centre of mass (and the LIPM zero-moment point) relative to
the sole of the stance foot while the other foot is in the air?

margin > 0: inside the convex hull of the stance sole points by that distance (m); < 0: outside.
ZMP = CoM_xy - (CoM_z / g) * CoM_acc_xy (CoM acceleration by central differences at 50 Hz, smoothed over 5 frames).

usage (retargeting python): python reference_balance.py CLIP.npz [F0 F1]   (frame window to list, default whole clip)
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import SOLE, qmat  # noqa: E402

MJCF = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"


def hull_margin(p, pts):
    """signed distance of p to the convex hull of pts (2D), positive inside."""
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    # gift wrapping
    from itertools import combinations
    best = np.inf
    inside = True
    n = len(pts)
    for i, j in combinations(range(n), 2):
        e = pts[j] - pts[i]
        nrm = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)
        side = (pts - pts[i]) @ nrm
        if (side >= -1e-9).all() or (side <= 1e-9).all():  # hull edge
            if (side <= 1e-9).all():
                nrm = -nrm
            dist = (p - pts[i]) @ nrm  # >= 0 inside
            best = min(best, dist)
    return best


def main(path, f0=None, f1=None):
    d = np.load(path, allow_pickle=True)
    m = mujoco.MjModel.from_xml_path(MJCF)
    dat = mujoco.MjData(m)
    names = [str(n) for n in d["joint_names"]]
    q = np.asarray(d["joint_pos"], float)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    T = len(q)
    com = np.zeros((T, 3)); sole = {s: np.zeros((T, len(SOLE), 3)) for s in "LR"}
    bid = {"L": m.body("left_ankle_roll_link").id, "R": m.body("right_ankle_roll_link").id}
    for t in range(T):
        dat.qpos[:] = m.qpos0
        dat.qpos[:7] = q[t, :7]
        dat.qpos[adr] = q[t, 7:]
        mujoco.mj_forward(m, dat)
        com[t] = dat.subtree_com[m.body("pelvis").id]
        for s in "LR":
            sole[s][t] = dat.xpos[bid[s]] + SOLE @ dat.xmat[bid[s]].reshape(3, 3).T
    k = np.ones(5) / 5
    sm = np.stack([np.convolve(np.pad(com[:, i], 2, mode="edge"), k, mode="valid") for i in range(3)], 1)
    acc = np.gradient(np.gradient(sm, axis=0), axis=0) * 50.0 ** 2
    zmp = sm[:, :2] - (sm[:, 2:3] / 9.81) * acc[:, :2]
    low = {s: sole[s][..., 2].min(1) for s in "LR"}
    floor = min(np.quantile(low[s], 0.2) for s in "LR")
    air = {s: low[s] - floor > 0.01 for s in "LR"}
    print(f"{path}\n frames {T}, floor {floor * 1000:.1f} mm")
    # single-support phases: one foot in the air, the other on the floor
    for swing, stance in (("L", "R"), ("R", "L")):
        ss = air[swing] & ~air[stance]
        runs, a = [], None
        for t in range(T + 1):
            on = t < T and ss[t]
            if on and a is None:
                a = t
            if not on and a is not None:
                if t - a >= 8:
                    runs.append((a, t - 1))
                a = None
        for a, b in runs:
            mc = np.array([hull_margin(com[t, :2], sole[stance][t, :, :2]) for t in range(a, b + 1)])
            mz = np.array([hull_margin(zmp[t], sole[stance][t, :, :2]) for t in range(a, b + 1)])
            print(f" swing {swing} / stance {stance}: frames {a}-{b} ({(b - a + 1) / 50:.2f} s), swing apex {100 * (low[swing][a:b + 1] - floor).max():.0f} cm | "
                  f"CoM margin cm: min {100 * mc.min():.1f}, median {100 * np.median(mc):.1f}, outside {100 * np.mean(mc < 0):.0f} % | "
                  f"ZMP margin cm: min {100 * mz.min():.1f}, median {100 * np.median(mz):.1f}, outside {100 * np.mean(mz < 0):.0f} %")
            if f0 is not None and a <= f1 and b >= f0:
                for t in range(max(a, f0), min(b, f1) + 1, 4):
                    print(f"    f{t}: swing sole {100 * (low[swing][t] - floor):5.1f} cm  CoM margin {100 * mc[t - a]:5.1f}  ZMP margin {100 * mz[t - a]:5.1f}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:4])) if len(sys.argv) > 2 else main(sys.argv[1])
