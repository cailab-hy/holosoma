#!/usr/bin/env python3
"""Reference side of failure_vs_rise.py, and the combined table.

Per clip frame (training MJCF, contacts and joint limits off): trunk lean and its rate, static and dynamic
(21-frame Savitzky-Golay, inverse dynamics) waist-pitch torque in the holding (backward) direction, and the FastSAC
waist-pitch PD envelope min(effort, kp * (q - target_min) + kd * qd) in the same direction. The waist torque depends
only on the motion of the body above the waist, so it is valid without foot contacts.

usage (retargeting python, repo root):
  python validation/results/x2_largebox_reference_fix/failure_vs_rise_ref.py DATA.npz PD_PARAMS.json
DATA.npz from failure_vs_rise.py; PD_PARAMS.json: {"x2"|"g1": {"waist_pitch_joint": {kp, kd, lo, hi, default, effort}}}
"""

import json
import sys

import mujoco
import numpy as np
from scipy.signal import savgol_filter

XML = {"g1": "src/holosoma/holosoma/data/robots/g1/g1_29dof.xml", "x2": "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"}
CLIP = {"g1": "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz",
        "x2": "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"}
FPS, T, BIN = 50.0, 325, 5


def reference(robot, pd):
    spec = mujoco.MjSpec.from_file(XML[robot])
    for p in list(spec.pairs):
        spec.delete(p)
    for e in list(spec.excludes):
        spec.delete(e)
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
    d = mujoco.MjData(m)
    q = np.load(CLIP[robot])["joint_pos"].astype(float)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
    qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    qv = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qv[t], (b - a) / FPS, q[a], q[b])
    qv_s = savgol_filter(qv, 21, 3, axis=0, mode="interp")
    qa_s = savgol_filter(qv, 21, 3, deriv=1, delta=1 / FPS, axis=0, mode="interp")
    lean, stat, dyn = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        d.qpos[:] = q[t]
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        stat[t] = d.qfrc_inverse[da]
        lean[t] = np.degrees(np.arccos(np.clip(d.xmat[torso].reshape(3, 3)[2, 2], -1, 1)))
        d.qvel[:] = qv_s[t]
        d.qacc[:] = qa_s[t]
        mujoco.mj_inverse(m, d)
        dyn[t] = d.qfrc_inverse[da]
    sgn = np.sign(np.median(stat[20:70]))
    p = pd[robot]["waist_pitch_joint"]
    bound = max(abs(p["lo"] - p["default"]), abs(p["hi"] - p["default"]))
    wq, wqd = q[:, qa], qv_s[:, da]
    # holding direction h = sign of the static load; PD torque tau = kp (target - q) - kd qd with target in
    # default +- bound, so the largest h * tau is kp (bound - h (q - default)) - kd h qd
    env = np.minimum(p["effort"], p["kp"] * (bound - sgn * (wq - p["default"])) - p["kd"] * sgn * wqd)
    return dict(lean=lean, rate=np.gradient(lean, 1 / FPS), stat=sgn * stat, dyn=sgn * dyn, env=env)


def main(data, params):
    D = np.load(data)
    pd = json.load(open(params))
    ref = {r: reference(r, pd) for r in ("x2", "g1")}
    tags = sorted({k.split("|")[0] for k in D.files}, key=["X2 new gains", "X2 new gains run1", "X2 old gains", "G1"].index)
    print("hazard = bad-tracking ends per 100 visited steps, late 40% of each collection; torso pitch err at failure: share of"
          " failures where the robot is bent further forward than the reference (lagging a rise) by > 10 deg")
    hdr = "frames   " + " ".join(f"{t[:14]:>14s}" for t in tags)
    hdr += " | X2 lean  rate  stat/dyn/env Nm   | G1 lean  rate  stat/dyn/env Nm"
    print(hdr)
    for b0 in range(0, T, BIN):
        s = slice(b0, b0 + BIN)
        cells = []
        for t in tags:
            v, f = D[f"{t}|visits"][s].sum(), D[f"{t}|fails"][s].sum()
            cells.append(f"{100 * f / max(v, 1):14.2f}")
        cols = []
        for r in ("x2", "g1"):
            R = ref[r]
            cols.append(f"{R['lean'][s].mean():4.0f} {R['rate'][s].mean():+5.0f}  {R['stat'][s].mean():4.1f}/{R['dyn'][s].max():4.1f}/{R['env'][s].min():4.1f}")
        print(f"{b0:3d}-{b0 + BIN - 1:3d}  " + " ".join(cells) + " | " + " | ".join(cols))
    print("\nper segment: share of all in-clip failures, hazard, and torso pitch error at failure")
    segs = {"stoop1 descend 0-29": (0, 30), "stoop1 hold 30-59": (30, 60), "stoop1 rise 60-104": (60, 105),
            "carry 105-209": (105, 210), "stoop2 descend 210-254": (210, 255), "stoop2 hold 255-284": (255, 285),
            "stoop2 rise 285-324": (285, 325)}
    for t in tags:
        print(f"== {t}")
        ff, pe = D[f"{t}|fail_frame"], D[f"{t}|pitch_err"]
        tot = len(ff)
        for name, (a, b) in segs.items():
            m = (ff >= a) & (ff < b)
            v = D[f"{t}|visits"][a:b].sum()
            lag = np.mean(pe[m] < -10) * 100 if m.any() else np.nan
            ahead = np.mean(pe[m] > 10) * 100 if m.any() else np.nan
            print(f"   {name:22s} failures {m.sum():5d} ({100 * m.sum() / max(tot, 1):4.1f}%), hazard {100 * m.sum() / max(v, 1):5.2f}/100 steps"
                  f" | torso pitch err p50 {np.median(pe[m]) if m.any() else np.nan:+6.1f} deg, robot behind (bent more) {lag:4.0f}%,"
                  f" ahead {ahead:4.0f}%")
    for r in ("x2", "g1"):
        R = ref[r]
        for name, (a, b) in segs.items():
            s = slice(a, b)
            print(f"{r} {name:22s} lean {R['lean'][s].min():3.0f}-{R['lean'][s].max():3.0f} deg, rate min {R['rate'][s].min():+5.0f} max {R['rate'][s].max():+5.0f} deg/s,"
                  f" static max {R['stat'][s].max():4.1f}, dynamic max {R['dyn'][s].max():4.1f} Nm, PD envelope min {R['env'][s].min():4.1f} Nm,"
                  f" frames dyn > env {int((R['dyn'][s] > R['env'][s]).sum())}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
