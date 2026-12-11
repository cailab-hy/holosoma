#!/usr/bin/env python3
"""G1 holds: what earns the undesired-contact penalty?  (hsretargeting python)
usage: python -B g1contacts.py DIR
Self-contact pairs within 5 mm (G1 MJCF collision capsules; the URDF has the same set: thigh = hip_roll_link, shin = knee_link,
upper arm = shoulder_yaw_link, forearm = elbow_link, hand = wrist_yaw_link (exempt), torso, pelvis), and the undesired-contact
count k from the reward residual (k = bodies other than feet / ankles / hands with > 1 N contact force)."""
import sys
from collections import Counter

import mujoco
import numpy as np

sys.path.insert(0, sys.argv[1])
from rewterms import terms  # noqa: E402

D = sys.argv[1]
REPO = "/home/cai/holosoma"
G1REF = f"{REPO}/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
spec = mujoco.MjSpec.from_file(f"{REPO}/src/holosoma/holosoma/data/robots/g1/g1_29dof.xml")
g = spec.worldbody.add_geom()
g.name = "floor"
g.type = mujoco.mjtGeom.mjGEOM_PLANE
g.size = [6, 6, 0.1]
m = spec.compile()
for i in range(m.ngeom):
    m.geom_margin[i] = 0.005
d = mujoco.MjData(m)
B = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i])  # noqa: E731
DEF = np.zeros(29)
DEF[[0, 6]] = -0.312
DEF[[3, 9]] = 0.669
DEF[[4, 10]] = -0.363
DEF[[15, 22]] = 0.2
DEF[16], DEF[23] = 0.2, -0.2
DEF[[18, 25]] = 0.6
EXEMPT = ("wrist_yaw_link", "ankle_roll_link", "foot_contact_point")
for tag, lab in (("G1", "late"), ("G1_3000_5919", "it 3000-5919")):
    _z = np.load(f"{D}/cache/raw_{tag}.npz")
    z = {k: _z[k] for k in _z.files}
    _m = np.load(f"{D}/cache/mj_{tag}.npz")
    mj = {k: _m[k] for k in _m.files}
    n = len(mj["lean"])
    zz = z
    t = terms(zz, mj, "g1", G1REF, n, "c")
    fr = z["frame"][:n]
    hold = (((fr >= 30) & (fr < 60)) | ((fr >= 255) & (fr < 285))) & (z["kstep"][:n] >= 30) & (z["dones"][:n] == 0) & z["same_next"][:n]
    for llo, lhi in ((30, 60), (75, 130)):
        idx = np.flatnonzero(hold & (mj["lean"] >= llo) & (mj["lean"] < lhi))
        if len(idx) < 50:
            continue
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(idx, min(20000, len(idx)), replace=False))
        k = np.round(-t["resid"][idx] / 0.01).astype(int)
        pairs, kb, rows_any = Counter(), [], 0
        for r in idx:
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = z["pp"][r], z["pq"][r], z["qo"][r] + DEF
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            bodies, seen = set(), set()
            for c in range(d.ncon):
                con = d.contact[c]
                if con.dist >= 0.005:
                    continue
                n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                if "foot" in n1 or "foot" in n2:
                    continue
                key = tuple(sorted((n1.replace("left_", "L_").replace("right_", "R_"), n2.replace("left_", "L_").replace("right_", "R_"))))
                seen.add(key)
                for gi in (con.geom1, con.geom2):
                    bn = B(gi) if gi != m.ngeom - 1 else "world"
                    if bn != "world" and not any(e in bn for e in EXEMPT):
                        bodies.add(bn)
            for key in seen:
                pairs[key] += 1
            rows_any += bool(seen)
            kb.append(len(bodies))
        kb = np.array(kb)
        print(flush=True)
        print(f"== G1 {lab} holds, lean {llo}-{lhi}: {len(idx)} rows; residual k: mean {k.mean():.2f}, k >= 1 {100*np.mean(k >= 1):.0f}%, "
              f"k distribution " + ", ".join(f"{a}: {100*b/len(k):.0f}%" for a, b in zip(*np.unique(k, return_counts=True))))
        print(f"   geometric self contacts < 5 mm: rows with any {100*rows_any/len(idx):.0f}%; non-exempt bodies touched (geometric) mean "
              f"{kb.mean():.2f}; agreement with k: corr {np.corrcoef(kb, k)[0, 1]:.2f}, exact {100*np.mean(kb == k):.0f}%")
        for key, c_ in pairs.most_common(10):
            print(f"     {key[0]:28s} - {key[1]:28s} {100*c_/len(idx):5.1f}%")
