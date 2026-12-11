#!/usr/bin/env python3
"""Hands vs legs: full distance distribution (mj_geomDistance, capsule surfaces) between each hand / forearm capsule and the leg
capsules (thigh, shin incl. X2 linkage brace, feet), plus the hand position relative to the own knee in the heading frame
(lateral: + = outward).  HP vs G1 teacher vs GM, settled late-40 % rows of the holds and rises (random 12000 per group).
usage: python -B handleg.py DIR   (hsretargeting python) -> out_handleg.txt"""
import sys

import mujoco
import numpy as np

D = sys.argv[1]
C = f"{D}/cache"
R = "/home/cai/holosoma/src/holosoma/holosoma/data/robots"
CFG = {"x2": dict(xml=f"{R}/x2/x2_ultra_29dof.xml", hand="hand_collision", farm=("elbow_collision", "wrist_pitch_collision"),
                  thigh=("thigh_collision", "hip_collision"), shin=("shin_collision", "linkage_brace_collision"), L=0.675),
       "g1": dict(xml=f"{R}/g1/g1_29dof.xml", hand="hand_collision", farm=("elbow_yaw_collision",), thigh=("thigh",), shin=("shin",), L=0.689)}
SEG = {"hold1": (30, 60), "rise1": (60, 105), "hold2": (255, 285), "rise2": (285, 325)}
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def P(x, q=(10, 50, 90), f="{:.1f}", scale=1.0):
    x = np.asarray(x, float) * scale
    x = x[np.isfinite(x)]
    return "/".join(f.format(v) for v in np.percentile(x, q)) if len(x) else "nan"


def run(tag, rb):
    c = CFG[rb]
    spec = mujoco.MjSpec.from_file(c["xml"])
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    d = mujoco.MjData(m)
    G = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
    Bn = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    feet = {s: [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(f"{s}_foot")] for s in ("left", "right")}
    z = np.load(f"{C}/raw_{tag}.npz")
    mj = np.load(f"{C}/mj_{tag}.npz")
    q = mj["q"]
    n = len(q)
    fr, ks = z["frame"][:n], z["kstep"][:n]
    pp, pq = z["pp"][:n], z["pq"][:n]
    rng = np.random.default_rng(0)
    say(f"== {tag}: distances in cm p10/50/90 and share < 1 / < 3 cm (min over L/R and over the leg capsules)")
    for s, (a, b) in SEG.items():
        idx = np.flatnonzero((ks >= 30) & (fr >= a) & (fr < b))
        idx = np.sort(rng.choice(idx, min(12000, len(idx)), replace=False))
        res = {k: np.zeros((len(idx), 2)) for k in ("h_own", "h_other", "h_feet", "f_legs", "lat", "fwd", "dz")}
        for r, i in enumerate(idx):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pp[i], pq[i], q[i]
            mujoco.mj_kinematics(m, d)
            fx = d.xmat[Bn("left_ankle_roll_link")].reshape(3, 3)[:, 0].copy()
            fx[2] = 0
            fx /= np.linalg.norm(fx)
            fy = np.array([-fx[1], fx[0], 0])
            for k, sd in enumerate(("left", "right")):
                ot = "right" if sd == "left" else "left"
                hg = G(f"{sd}_{c['hand']}")
                own = [G(f"{sd}_{x}") for x in c["thigh"] + c["shin"]]
                oth = [G(f"{ot}_{x}") for x in c["thigh"] + c["shin"]]
                res["h_own"][r, k] = min(mujoco.mj_geomDistance(m, d, hg, x, 0.5, None) for x in own)
                res["h_other"][r, k] = min(mujoco.mj_geomDistance(m, d, hg, x, 0.5, None) for x in oth)
                res["h_feet"][r, k] = min(mujoco.mj_geomDistance(m, d, hg, x, 0.5, None) for x in feet["left"] + feet["right"])
                res["f_legs"][r, k] = min(mujoco.mj_geomDistance(m, d, G(f"{sd}_{fa}"), x, 0.5, None) for fa in c["farm"] for x in own + oth)
                v = d.geom_xpos[hg] - d.xpos[Bn(f"{sd}_knee_link")]
                sgn = 1 if sd == "left" else -1
                res["lat"][r, k] = sgn * (v @ fy) / c["L"]
                res["fwd"][r, k] = (v @ fx) / c["L"]
                res["dz"][r, k] = v[2] / c["L"]
        hmin = np.minimum(res["h_own"], res["h_other"]).min(1)
        say(f"   {s}: n {len(idx)} | hand-leg {P(hmin, scale=100)} (<1 {100*np.mean(hmin < 0.01):.1f}%, <3 {100*np.mean(hmin < 0.03):.1f}%), "
            f"of which own leg {P(res['h_own'].min(1), (50,), scale=100)} | hand-feet {P(res['h_feet'].min(1), (50,), scale=100)} | "
            f"forearm-leg {P(res['f_legs'].min(1), scale=100)} (<1 {100*np.mean(res['f_legs'].min(1) < 0.01):.1f}%) | hand centre vs own knee / L: "
            f"lateral(out +) {P(res['lat'].mean(1), f='{:.2f}')}, fwd {P(res['fwd'].mean(1), f='{:.2f}')}, dz {P(res['dz'].mean(1), f='{:.2f}')}")


run("HP", "x2")
run("GM", "x2")
run("G1", "g1")
open(f"{D}/out_handleg.txt", "w").write("\n".join(OUT) + "\n")
