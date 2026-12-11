#!/usr/bin/env python3
"""Where do the largebox FastSAC teachers fail: descending, holding or rising out of the stoops?

Per dataset (late 40% of the collection by next_global_step) and per 5-frame bin of the reference clip:
  hazard   bad-tracking terminations per 100 visited steps (motion_time_step = clip frame + 100; the collect preset adds
           2 s of default pose before and after the 325-frame clip, verified against the reference joints in the critic
           observation)
  torso    at the failing steps, the torso pitch error about the robot's lateral axis (critic motion_ref_ori_b,
           R = R_robot_torso^T R_ref_torso; + = the reference leans further forward than the robot, - = the robot is
           still bent further forward than the reference, i.e. lags a rise)
Reference columns (from the clip, training MJCF, contacts and limits off): trunk lean, lean rate, static waist-pitch
load, waist-pitch and summed hip-pitch inverse-dynamics demand (21-frame Savitzky-Golay derivatives) against the
FastSAC PD envelope kp * (range + q) (+ kd * qd), the robot's static limit.

usage (hssim python for h5py; mujoco from the retargeting python is not needed here, the reference columns are
computed by failure_vs_rise_ref.py)
"""

import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as Rot

FILES = {
    "X2 new gains": "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
    "X2 new gains run1": "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.run1_20261207.h5",
    "X2 old gains": "/home/cai/holosoma_trash/x2_old_gains_20261207/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
    "G1": "offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
}
PREPEND, T, BIN = 100, 325, 5
CHUNK = 200_000


def main(out):
    res = {}
    for tag, path in FILES.items():
        with h5py.File(path, "r") as f:
            gs = f["next_global_step"][:]
            ts = f["motion_time_step"][:]
            bad = f["next_done_bad_tracking"][:].astype(bool)
            late = gs >= np.quantile(gs, 0.6)
            frame = ts - PREPEND
            inclip = (frame >= 0) & (frame < T)
            visits = np.bincount(frame[late & inclip], minlength=T)
            fails = np.bincount(frame[late & inclip & bad], minlength=T)
            sel = np.flatnonzero(late & inclip & bad)
            ori = np.empty((len(sel), 6), np.float32)
            co = f["critic_observations"]
            k = 0
            for s0 in range(0, len(gs), CHUNK):
                s1 = min(s0 + CHUNK, len(gs))
                m = sel[(sel >= s0) & (sel < s1)]
                if len(m):
                    ori[k:k + len(m)] = co[s0:s1, 151:157][m - s0]
                    k += len(m)
        c = ori.reshape(-1, 3, 2)
        c1, c2 = c[:, :, 0], c[:, :, 1]
        R = np.stack([c1, c2, np.cross(c1, c2)], -1)
        rv = np.degrees(Rot.from_matrix(R).as_rotvec())
        res[tag] = dict(visits=visits, fails=fails, fail_frame=frame[sel], pitch_err=rv[:, 1], ang_err=np.linalg.norm(rv, axis=1))
        print(f"{tag}: late steps in clip {visits.sum():,}, bad-tracking ends {fails.sum():,}", flush=True)
    np.savez(out, **{f"{t}|{k}": v for t, r in res.items() for k, v in r.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "failure_vs_rise_data.npz")
