#!/usr/bin/env python3
"""Frame table of the second kick of a kick2 clip: feet, pelvis, stance-leg and kick-leg joints, static CoM margin.

usage (retargeting python): python inspect_kick2.py CLIP.npz [F0 F1 STEP]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/kick2_posture")
from build_kick2_posture import SOLE, Robot, hull_margin  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

path = sys.argv[1]
f0, f1, st = (int(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (186, 272, 4)
d = np.load(path, allow_pickle=True)
names = [str(n) for n in d["joint_names"]]
q = np.asarray(d["joint_pos"], float)
rb = Robot(names)
J = lambda t, j: np.degrees(q[t, 7 + names.index(j)])  # noqa: E731
print(path)
print(" frame | L sole low mm tilt yaw | R sole low cm tilt | pelvis tilt, xy cm, z | CoM margin on L sole cm | L hip p/r/y knee ank p/r | R hip p/r/y knee ank p/r")
for t in range(f0, f1 + 1, st):
    out = []
    for s in ("left", "right"):
        p, R = rb.foot(q[t], s)
        pts = p + SOLE @ R.T
        out.append((pts, np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
    com = rb.com(q[t])
    pl = out[0][0][:, :2]
    mg = hull_margin(com[:2], pl[ConvexHull(pl).vertices])
    tilt = np.degrees(np.arccos(np.clip(Rot.from_quat(q[t, [4, 5, 6, 3]]).apply([0, 0, 1.0])[2], -1, 1)))
    print(f" {t:4d} | {1000 * out[0][0][:, 2].min():6.1f} {out[0][1]:5.1f} {out[0][2]:6.1f} | {100 * out[1][0][:, 2].min():5.1f} {out[1][1]:5.1f} | "
          f"{tilt:4.0f} ({100 * q[t, 0]:6.1f},{100 * q[t, 1]:6.1f}) {100 * q[t, 2]:5.1f} | {100 * mg:+5.1f} | "
          + " ".join(f"{J(t, 'left_' + j + '_joint'):4.0f}" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")) + " | "
          + " ".join(f"{J(t, 'right_' + j + '_joint'):4.0f}" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")))
