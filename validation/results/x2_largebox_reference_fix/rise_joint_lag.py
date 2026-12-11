#!/usr/bin/env python3
"""Which joints lag in the largebox rises? Robot minus reference joint angle (deg) at the bad-tracking failures inside
the two rises (frames 60-104, 285-324), and over all late steps in the same frames, for the X2 teachers and G1.

critic_observations: dof_pos minus default at [35:64], reference joint positions at [93:122] (absolute).
X2 / G1 dof order: left leg 0-5 (hip pitch 0, knee 3), right leg 6-11 (hip pitch 6, knee 9), waist yaw/pitch/roll 12-14.
usage (hssim python, repo root): python validation/results/x2_largebox_reference_fix/rise_joint_lag.py
"""

import h5py
import numpy as np

from holosoma.config_values import robot

FILES = {
    "X2 new gains": ("x2_ultra_29dof", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5"),
    "X2 old gains": ("x2_ultra_29dof",
                     "/home/cai/holosoma_trash/x2_old_gains_20261207/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5"),
    "G1": ("g1_29dof", "offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5"),
}
PREPEND, CHUNK = 100, 200_000
RISES = {"rise1 60-104": (60, 105), "rise2 285-324": (285, 325)}
JOINTS = {"hip pitch (L+R)/2": [0, 6], "knee (L+R)/2": [3, 9], "ankle pitch (L+R)/2": [4, 10], "waist pitch": [13]}

for tag, (rname, path) in FILES.items():
    R = getattr(robot, rname)
    default = np.array([R.init_state.default_joint_angles.get(n, 0.0) for n in R.dof_names])
    with h5py.File(path, "r") as f:
        gs = f["next_global_step"][:]
        frame = f["motion_time_step"][:] - PREPEND
        bad = f["next_done_bad_tracking"][:].astype(bool)
        late = gs >= np.quantile(gs, 0.6)
        inrise = np.zeros(len(gs), bool)
        for a, b in RISES.values():
            inrise |= (frame >= a) & (frame < b)
        sel = np.flatnonzero(late & inrise)
        rows = np.empty((len(sel), 58), np.float32)
        co = f["critic_observations"]
        k = 0
        for s0 in range(0, len(gs), CHUNK):
            s1 = min(s0 + CHUNK, len(gs))
            m = sel[(sel >= s0) & (sel < s1)]
            if len(m):
                blk = co[s0:s1]
                rows[k:k + len(m), :29] = blk[m - s0, 35:64]
                rows[k:k + len(m), 29:] = blk[m - s0, 93:122]
                k += len(m)
    q = rows[:, :29] + default
    err = np.degrees(q - rows[:, 29:])
    fr, fb = frame[sel], bad[sel]
    print(f"\n== {tag}  (robot - reference, deg; + hip pitch / waist pitch = more forward-bent? sign per joint axis)")
    for rn, (a, b) in RISES.items():
        win = (fr >= a) & (fr < b)
        for lab, msk in (("failing steps", win & fb), ("all steps", win)):
            line = f"  {rn:13s} {lab:13s} n={msk.sum():7d}"
            for jn, ix in JOINTS.items():
                e = err[msk][:, ix].mean(1)
                line += f" | {jn} {np.median(e):+6.1f}"
            print(line)
    # reference joint ranges in the rises, for the sign
    print("  reference hip pitch at rise start/end (deg):",
          *(f"{rn}: {np.degrees(np.median(rows[(fr == a), 29 + 0])):+.0f} -> {np.degrees(np.median(rows[(fr == b - 1), 29 + 0])):+.0f}"
            for rn, (a, b) in RISES.items()))
