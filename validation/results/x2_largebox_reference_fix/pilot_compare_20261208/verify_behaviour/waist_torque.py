"""Commanded waist-pitch torque from the recorded actions: tau = clip(40 (a - q) - 5 qd, +-24) (X2 run config: P control, action_scale 1, default 0)."""
import sys
import h5py
import numpy as np
sys.path.insert(0, "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/behaviour")
from stage_a import DS, REPO
fd = sys.argv[1]
WP = 13
for tag in sys.argv[2:]:
    rb, path, clip, _ = DS[tag]
    d = np.load(f"{fd}/feat_{tag}.npz")
    fr, sf, gs = d["frame"], d["start_frame"], d["gs"]
    u = (gs - gs.min()) / (gs.max() - gs.min())
    f = h5py.File(f"{REPO}/{path}", "r")
    a = f["actions"][:, WP]
    N = len(a)
    qd = np.empty(N, np.float32)
    q = np.empty(N, np.float32)
    for s0 in range(0, N, 400000):
        c = f["critic_observations"][s0:s0 + 400000, 35:93]
        q[s0:s0 + len(c)] = c[:, WP]          # dof_pos - default (default 0 for waist pitch)
        qd[s0:s0 + len(c)] = c[:, 29 + WP]
    tau_raw = 40 * (a - q) - 5 * qd
    lr = d["lean_rec"]
    for seg, (lo, hi) in (("hold1", (30, 60)), ("rise1", (60, 105)), ("hold2", (255, 285)), ("rise2", (285, 325))):
        for per, pm in (("late", u >= 0.6), ("last5", u >= 0.95)):
            m = pm & (fr >= lo) & (fr < hi) & (sf <= fr - 30)
            if m.sum() < 10:
                continue
            t = tau_raw[m]
            print(f"{tag} {seg} {per}: n {m.sum()}, commanded waist-pitch torque p10/p50/p90 {np.percentile(t,10):6.1f} {np.median(t):6.1f} {np.percentile(t,90):6.1f} Nm;"
                  f" |tau| >= 24 (saturated) {100*np.mean(np.abs(t)>=24):3.0f}% (tau <= -24: {100*np.mean(t<=-24):3.0f}%); action-q p50 {np.degrees(np.median(a[m]-q[m])):5.1f} deg;"
                  f" lean p50 {np.median(lr[m]):.0f}")
