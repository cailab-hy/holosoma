#!/usr/bin/env python3
"""Stage R (hsretargeting python, mujoco): X2 GM reference (feetcom/orig_fixed) vs G1 reference, per frame.

usage: python -B ref_compare.py DIR
Per frame: trunk lean, lowest point of each hand collision capsule above the floor, shoulder height, CoM vs the feet
support hull (signed distance, + inside) and forward offset to the toe / heel line, static waist-pitch demand (contacts
off, qvel = qacc = 0) vs the waist-pitch PD ceiling. Body dimensions: mass, upper-body mass, standing heights, arm and leg
length, "reach slack" = straight-arm reach from the shoulder - shoulder height (> 0: a straight arm hanging down would
reach the floor at that trunk pose).
"""
import sys

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

D = sys.argv[1]
R = "/home/cai/holosoma"
CFG = {
    "X2": dict(xml=f"{R}/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml",
               ref=f"{R}/validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz",
               hand="wrist_roll_link", hcap=(np.array([0, 0, -0.08]), np.array([0, 0, -0.14]), 0.044), wp="waist_pitch_joint",
               kp=40.0, bound=0.64, eff=48.0, feet=r"_foot\d_collision", elbow="elbow_link"),
    "G1": dict(xml=f"{R}/src/holosoma/holosoma/data/robots/g1/g1_29dof.xml",
               ref=f"{R}/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz",
               hand="wrist_yaw_link", hcap=(np.array([0.05, 0, 0]), np.array([0.10, 0, 0]), 0.05), wp="waist_pitch_joint",
               kp=28.501246196, bound=0.52, eff=50.0, feet=r"_foot\d_collision", elbow="elbow_link"),
}
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "carry": (105, 210), "desc2": (210, 255), "hold2": (255, 285),
       "rise2": (285, 325)}


def build(xml):
    spec = mujoco.MjSpec.from_file(xml)
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    m.dof_damping[:] = 0
    m.dof_frictionloss[:] = 0
    return m


def hull_margin(pts, p):
    h = ConvexHull(pts)
    return -np.max(h.equations[:, :2] @ p + h.equations[:, 2])


def analyse(name, c, out):
    import re
    m = build(c["xml"])
    d = mujoco.MjData(m)
    B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    G = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
    feet = [g for g in range(m.ngeom) if re.search(c["feet"], mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    wpj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c["wp"])
    wq, wv = m.jnt_qposadr[wpj], m.jnt_dofadr[wpj]
    torso, pel = B("torso_link"), B("pelvis")
    hb = {s: B(f"{s}_{c['hand']}") for s in ("left", "right")}
    sh = {s: B(f"{s}_shoulder_pitch_link") for s in ("left", "right")}
    el = {s: B(f"{s}_{c['elbow']}") for s in ("left", "right")}
    e0, e1, rh = c["hcap"]
    up = [b for b in range(m.nbody) if b == torso or m.body_parentid[b] != 0 and _anc(m, b, torso)]
    mass, upmass = m.body_subtreemass[pel], sum(m.body_mass[b] for b in up)
    ref = np.load(c["ref"])
    jp = ref["joint_pos"]
    T = len(jp)
    o = {k: np.zeros((T,) + s) for k, s in (("lean", ()), ("hz", (2,)), ("shz", (2,)), ("hull", ()), ("fwd_toe", ()),
                                              ("fwd_heel", ()), ("static", ()), ("ceil", ()), ("wq", ()), ("slack", (2,)),
                                              ("comz", ()), ("hand_fwd", (2,)), ("pelz", ()))}

    def hand_low(s):
        Rb = d.xmat[hb[s]].reshape(3, 3)
        z = [d.xpos[hb[s]][2] + Rb[2] @ e for e in (e0, e1)]
        return min(z) - rh

    # straight-arm length: shoulder pitch origin -> far end of the hand capsule with every arm joint at 0 except shoulder roll
    # (maximised over the elbow range, other arm joints at 0: G1's elbow zero is a 90 deg bend)
    ej = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_elbow_joint")
    arm0 = 0.0
    for qe in np.linspace(m.jnt_range[ej, 0], m.jnt_range[ej, 1], 200):
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[m.jnt_qposadr[ej]] = qe
        mujoco.mj_kinematics(m, d)
        Rb = d.xmat[hb["left"]].reshape(3, 3)
        tips = [d.xpos[hb["left"]] + Rb @ e for e in (e0, e1)]
        r_ = max(np.linalg.norm(t - d.xpos[sh["left"]]) for t in tips) + rh
        if r_ > arm0:
            arm0, qe_best = r_, qe
    print(f"{name}: max straight reach {arm0:.3f} m at elbow {qe_best:.2f} rad (range {m.jnt_range[ej]})")
    for f in range(T):
        d.qpos[:] = jp[f]
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        Rt = d.xmat[torso].reshape(3, 3)
        o["lean"][f] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        o["static"][f] = d.qfrc_inverse[wv]
        o["wq"][f] = d.qpos[wq]
        o["ceil"][f] = -c["kp"] * (c["bound"] + d.qpos[wq])
        fx = d.xmat[pel].reshape(3, 3)[:, 0].copy()
        fx[2] = 0
        fx /= np.linalg.norm(fx)
        pts = []
        for g in feet:
            p, Rg, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            for sgn in (-1, 1):
                pts.append((p + sgn * Rg[:, 2] * sz[1])[:2])
        pts = np.array(pts)
        com = d.subtree_com[pel]
        o["comz"][f] = com[2]
        o["pelz"][f] = d.xpos[pel][2]
        o["hull"][f] = hull_margin(pts, com[:2])
        proj = pts @ fx[:2]
        o["fwd_toe"][f] = proj.max() + 0.0 - com[:2] @ fx[:2]   # > 0: CoM behind the toe line
        o["fwd_heel"][f] = com[:2] @ fx[:2] - proj.min()       # > 0: CoM ahead of the heel line
        for k, s in enumerate(("left", "right")):
            o["hz"][f, k] = hand_low(s)
            o["shz"][f, k] = d.xpos[sh[s]][2]
            o["slack"][f, k] = arm0 - d.xpos[sh[s]][2]
            Rb = d.xmat[hb[s]].reshape(3, 3)
            o["hand_fwd"][f, k] = (d.xpos[hb[s]] + Rb @ e1)[:2] @ fx[:2] - proj.max()  # hand tip ahead of toe line
    # standing (default pose from the clip's first frame) heights
    d.qpos[:] = jp[0]
    mujoco.mj_kinematics(m, d)
    stand = dict(pelz=d.xpos[pel][2], shz=d.xpos[sh["left"]][2], torso_z=d.xpos[torso][2])
    # leg length: hip pitch origin -> lowest foot point with straight legs
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_kinematics(m, d)
    low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
    leg = d.xpos[B("left_hip_pitch_link")][2] - low
    sh_full = d.xpos[sh["left"]][2] - low
    head = [g for g in range(m.ngeom) if "head" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    np.savez(f"{out}/ref_{name}.npz", **o)
    return o, dict(mass=mass, upmass=upmass, arm=arm0, leg=leg, sh_full=sh_full, **stand, T=T, eff=c["eff"], kp=c["kp"], bound=c["bound"])


def _anc(m, b, a):
    while b != 0:
        if b == a:
            return True
        b = m.body_parentid[b]
    return False


L = []
res = {}
for nm, c in CFG.items():
    res[nm] = analyse(nm, c, f"{D}/cache")
for nm, (o, dm) in res.items():
    L.append(f"== {nm} reference: mass {dm['mass']:.1f} kg, upper body (torso subtree) {dm['upmass']:.1f} kg ({100*dm['upmass']/dm['mass']:.0f}%); "
             f"straight-legs shoulder height {100*dm['sh_full']:.1f} cm, leg (hip pitch -> sole) {100*dm['leg']:.1f} cm, straight arm "
             f"(shoulder pitch origin -> hand capsule tip) {100*dm['arm']:.1f} cm = {dm['arm']/dm['leg']:.2f} x leg, "
             f"{dm['arm']/dm['sh_full']:.2f} x shoulder height; clip frame 0: pelvis z {100*dm['pelz']:.1f} cm, shoulder z {100*dm['shz']:.1f} cm")
    L.append(f"   waist-pitch PD ceiling (target on the bound {dm['bound']}, kp {dm['kp']:.1f}): {dm['kp']*(dm['bound']+0.314 if nm=='X2' else dm['bound']+0.52):.1f} Nm at the stop; effort {dm['eff']}")
    L.append(f"   {'seg':6s} lean p50(min-max) | hand low z cm L/R p50 (min) | shoulder z cm | reach slack cm | hand tip ahead of toes cm | "
             f"CoM hull margin cm p50 (min) | CoM behind toe line cm | static waist Nm p50 (min) | ceiling p50 | static/ceiling")
    for s, (a, b) in SEG.items():
        sl = slice(a, b)
        L.append(f"   {s:6s} {np.median(o['lean'][sl]):5.1f} ({o['lean'][sl].min():4.1f}-{o['lean'][sl].max():4.1f}) | "
                 f"{100*np.median(o['hz'][sl,0]):5.1f}/{100*np.median(o['hz'][sl,1]):5.1f} ({100*o['hz'][sl].min():5.1f}) | "
                 f"{100*np.median(o['shz'][sl]):5.1f} | {100*np.median(o['slack'][sl]):6.1f} | {100*np.median(o['hand_fwd'][sl]):6.1f} | "
                 f"{100*np.median(o['hull'][sl]):5.1f} ({100*o['hull'][sl].min():5.1f}) | {100*np.median(o['fwd_toe'][sl]):5.1f} | "
                 f"{np.median(o['static'][sl]):6.1f} ({o['static'][sl].min():6.1f}) | {np.median(o['ceil'][sl]):6.1f} | "
                 f"{np.median(o['static'][sl]/o['ceil'][sl]):.2f}")
txt = "\n".join(L)
print(txt)
open(f"{D}/out_ref_compare.txt", "w").write(txt + "\n")
