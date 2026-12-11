#!/usr/bin/env python3
"""Decompose the interval-ID waist-pitch demand into static, velocity, and acceleration parts by dof group, for HP rows resting at
the waist stop vs off-stop rows (same construction as mjfeat: mid state, mean velocity, (v1 - v0) / 0.02).
usage: python -B iddecomp.py DIR -> out_iddecomp.txt"""
import sys

import mujoco
import numpy as np

D = sys.argv[1]
C = f"{D}/cache"
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def P(x, q=(10, 50, 90), f="{:.1f}"):
    return "/".join(f.format(v) for v in np.percentile(np.asarray(x, float), q))


z = np.load(f"{C}/raw_HP.npz")
mj = np.load(f"{C}/mj_HP.npz")
n = len(mj["lean"])
K = ("frame", "kstep", "dones", "same_next", "qd", "nqd", "pp", "pq", "npp", "npq", "v", "w", "nv", "nw")
r = {k: z[k][:n] for k in K}
q, nq = mj["q"].astype(np.float64), mj["nq"].astype(np.float64)
fr = r["frame"].astype(int)
hc = (mj["fd"][:, 0, :] < 0.005).any(1)
ok = (r["kstep"] >= 30) & (r["dones"] == 0) & r["same_next"] & (mj["id_valid"] == 1) & ~hc
stoop = ((fr >= 0) & (fr < 105)) | ((fr >= 210) & (fr < 325))
w13, nw13 = q[:, 13], nq[:, 13]
rest = ok & stoop & (w13 >= 0.305) & (nw13 >= 0.305) & (np.abs(r["qd"][:, 13]) < 0.05) & (np.abs(r["nqd"][:, 13]) < 0.05)
off = ok & stoop & (w13 < 0.28) & (nw13 < 0.28)
spec = mujoco.MjSpec.from_file(XML)
m = spec.compile()
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
d = mujoco.MjData(m)
WD = 6 + 13


def qvel_of(pq, v, w, qd):
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, pq)
    return np.r_[Rm.reshape(3, 3) @ v, w, qd]


GROUPS = {"base lin": list(range(0, 3)), "base ang": list(range(3, 6)), "legs": list(range(6, 18)), "waist": list(range(18, 21)),
          "arms": list(range(21, 35))}
rng = np.random.default_rng(0)
for lab, msk in (("resting at the stop", rest), ("off stop (q < 0.28)", off)):
    idx = rng.choice(np.flatnonzero(msk), 3000, replace=False)
    res = {k: [] for k in ["full", "static", "vel"] + list(GROUPS) + ["pel_alpha", "pel_omega"]}
    for i in idx:
        pqm = r["pq"][i] + r["npq"][i]
        pqm = pqm / np.linalg.norm(pqm)
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = 0.5 * (r["pp"][i] + r["npp"][i]), pqm, 0.5 * (q[i] + nq[i])
        v0 = qvel_of(r["pq"][i].astype(np.float64), r["v"][i], r["w"][i], r["qd"][i])
        v1 = qvel_of(r["npq"][i].astype(np.float64), r["nv"][i], r["nw"][i], r["nqd"][i])
        vm, acc = 0.5 * (v0 + v1), (v1 - v0) / 0.02
        d.qvel[:], d.qacc[:] = vm, acc
        mujoco.mj_inverse(m, d)
        res["full"].append(d.qfrc_inverse[WD])
        d.qvel[:], d.qacc[:] = 0, 0
        mujoco.mj_inverse(m, d)
        s0 = d.qfrc_inverse[WD]
        res["static"].append(s0)
        d.qvel[:], d.qacc[:] = vm, 0
        mujoco.mj_inverse(m, d)
        res["vel"].append(d.qfrc_inverse[WD] - s0)
        for g, ids in GROUPS.items():
            a = np.zeros(m.nv)
            a[ids] = acc[ids]
            d.qvel[:], d.qacc[:] = 0, a
            mujoco.mj_inverse(m, d)
            res[g].append(d.qfrc_inverse[WD] - s0)
        res["pel_alpha"].append(acc[4])
        res["pel_omega"].append(vm[4])
    R_ = {k: np.array(v) for k, v in res.items()}
    say(f"== {lab}: {len(idx)} rows; waist-pitch Nm p10/50/90: full ID {P(R_['full'])}, static {P(R_['static'])}, velocity terms {P(R_['vel'])}")
    say("   acceleration parts: " + ", ".join(f"{g} {P(R_[g])}" for g in GROUPS))
    say(f"   pelvis-frame angular acceleration about y (local, rad/s^2) p10/50/90 {P(R_['pel_alpha'])}, angular velocity y {P(R_['pel_omega'], f='{:.2f}')}")
open(f"{D}/out_iddecomp.txt", "w").write("\n".join(OUT) + "\n")
