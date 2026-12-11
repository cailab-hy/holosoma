#!/usr/bin/env python3
"""G1 late rows: undesired-contact count k (reward residual) vs hip flexion.  usage: python -B g1_hipflex.py DIR"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from rewterms import terms  # noqa: E402

D = sys.argv[1]
_z = np.load(f"{D}/cache/raw_G1.npz")
z = {k: _z[k] for k in _z.files}
_m = np.load(f"{D}/cache/mj_G1.npz")
mj = {k: _m[k] for k in _m.files}
n = len(mj["lean"])
t = terms(z, mj, "g1", "/home/cai/holosoma/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz", n, "c")
ok = (z["dones"][:n] == 0) & z["same_next"][:n] & (z["kstep"][:n] >= 30)
k = np.round(-t["resid"] / 0.01)
hp = np.degrees(z["qo"][:n, [0, 6]] - 0.312).mean(1)
kn = np.degrees(z["qo"][:n, [3, 9]] + 0.669).mean(1)
print("G1 late, non-terminal settled rows: undesired-contact bodies k (reward residual / -0.01) by mean hip pitch (deg, negative = flexion)")
for lo, hi in [(-110, -90), (-90, -80), (-80, -70), (-70, -60), (-60, -40), (-40, 0), (0, 90)]:
    mm = ok & (hp >= lo) & (hp < hi)
    if mm.sum() < 200:
        continue
    print(f"  hip pitch {lo:5d}..{hi:4d}: n {mm.sum():6d} k>=1 {100*np.mean(k[mm] >= 1):5.1f}% k>=3 {100*np.mean(k[mm] >= 3):5.1f}% mean k {k[mm].mean():.2f} | "
          f"knee p50 {np.median(kn[mm]):.0f} lean p50 {np.median(mj['lean'][mm]):.0f}")
ref = np.load("/home/cai/holosoma/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz")
q = ref["joint_pos"][:, 7:]
print(f"G1 reference hip pitch deg in hold1 / hold2: {np.degrees(q[30:60, [0, 6]].mean()):.0f} / {np.degrees(q[255:285, [0, 6]].mean()):.0f}")
