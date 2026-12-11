#!/usr/bin/env python3
"""Compare observed base_ang_vel with the finite-difference angular velocity of the reconstructed pelvis orientation."""
import sys

import h5py
import numpy as np

sys.path.insert(0, "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/behaviour")
from stage_a import DS, REPO, qmat, six  # noqa: E402


def logm(R):
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v * (th / np.maximum(2 * np.sin(th), 1e-9))[..., None]


for tag in sys.argv[1:]:
    rb, path, clip, _ = DS[tag]
    f = h5py.File(f"{REPO}/{path}", "r")
    s0, s1 = 1_500_000, 1_700_000
    c = f["critic_observations"][s0:s1].astype(np.float64)
    ts = f["motion_time_step"][s0:s1]
    eid = f["episode_id"][s0:s1]
    fr = ts - 100
    mo = np.load(f"{REPO}/{clip}")
    bn = list(mo["body_names"])
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    ok = (fr >= 0) & (fr < 325)
    i = np.flatnonzero(ok[:-1] & ok[1:] & (eid[:-1] == eid[1:]) & (fr[1:] == fr[:-1] + 1))
    def Rp(rows):
        E = six(c[rows, 151:157])
        Rr = RT[fr[rows]] @ np.swapaxes(E, -1, -2)
        B0 = six(c[rows, 160:166])
        return Rr @ B0
    R0, R1 = Rp(i), Rp(i + 1)
    wb_fd = logm(np.swapaxes(R0, -1, -2) @ R1) / 0.02  # body frame
    ww_fd = logm(R1 @ np.swapaxes(R0, -1, -2)) / 0.02  # world frame
    wobs = 0.5 * (c[i, 29:32] + c[i + 1, 29:32])
    pel = np.degrees(np.arccos(np.clip(R0[:, 2, 2], -1, 1)))
    for nm, m in (("pelvis tilt < 20", pel < 20), ("pelvis tilt > 45", pel > 45)):
        eb = np.linalg.norm(wobs[m] - wb_fd[m], axis=-1)
        ew = np.linalg.norm(wobs[m] - ww_fd[m], axis=-1)
        print(f"{tag} {nm}: n {m.sum()}, |w_obs| p50 {np.median(np.linalg.norm(wobs[m], axis=-1)):.2f};"
              f" |w_obs - w_fd(body)| p50 {np.median(eb):.3f} p90 {np.percentile(eb, 90):.3f};"
              f" |w_obs - w_fd(world)| p50 {np.median(ew):.3f} p90 {np.percentile(ew, 90):.3f}")
