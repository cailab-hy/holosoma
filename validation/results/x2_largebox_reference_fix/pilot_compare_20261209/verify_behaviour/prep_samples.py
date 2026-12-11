#!/usr/bin/env python3
"""Select stoop states for MuJoCo (hssim python).  usage: python -B prep_samples.py DIR

Per selected row t (late 40%, episode started >= 30 frames earlier, non-done, next row same episode):
  the pre-step state (critic obs t) and post-step state (next_critic obs t) reconstructed as full MuJoCo states:
  pelvis pose (clip frame), 29 joints (dof_pos - default_biased + default; waist from pelvis-in-torso, bias-free),
  joint velocities, pelvis lin/ang velocity (pelvis frame), tracked body positions in the torso frame (for FK checks).
Also all rows of a few W48 full runs (for the time-series renders).
"""
import sys

import h5py
import numpy as np

sys.path.insert(0, sys.argv[1])
from extract import DS, PRE, T, TRACK, mat2quat, qmat, six  # noqa: E402

D = sys.argv[1]
FR = list(range(0, 105)) + list(range(210, 324))
PER = 30


def state(c, fr, RT, PT, default):
    E = six(c[:, 151:157])
    Rr = RT[fr] @ np.swapaxes(E, -1, -2)
    posb = c[:, 157:160]
    B = six(c[:, 160:244].reshape(-1, 14, 6))
    bp = c[:, 244:286].reshape(-1, 14, 3)
    pt = PT[fr] - np.einsum("nij,nj->ni", Rr, posb)
    Rp = Rr @ B[:, 0]
    pp = pt + np.einsum("nij,nj->ni", Rr, bp[:, 0])
    q = c[:, 35:64] + default
    M = np.swapaxes(B[:, 0], -1, -2)
    q[:, 13] = np.arcsin(np.clip(-M[:, 2, 0], -1, 1))
    q[:, 14] = np.arctan2(M[:, 2, 1], M[:, 2, 2])
    q[:, 12] = np.arctan2(M[:, 1, 0], M[:, 0, 0])
    return dict(pp=pp, pq=mat2quat(Rp), q=q, qd=c[:, 64:93].copy(), w=c[:, 29:32].copy(), v=c[:, 32:35].copy(),
                bp=bp, Rt=Rr, a=c[:, 0:29].copy())


def main():
    rng = np.random.default_rng(1)
    out = {}
    for tag in ("W48", "CAP"):
        path, clip, _, _ = DS[tag]
        d = np.load(f"{D}/cache/feat_{tag}.npz")
        from holosoma.config_values import robot
        R = robot.x2_ultra_29dof
        default = np.array([R.init_state.default_joint_angles.get(n, 0.0) for n in R.dof_names])
        mo = np.load(clip)
        bn = list(mo["body_names"])
        RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
        PT = mo["body_pos_w"][:, bn.index("torso_link")].astype(np.float64)
        fr = d["frame"].astype(int)
        gs = d["gs"]
        late = gs >= np.quantile(gs, 0.6)
        ok = late & (d["start_frame"].astype(int) <= fr - 30) & (d["dones"] == 0) & d["same_next"]
        pick = []
        for f0 in FR:
            c = np.flatnonzero(ok & (fr == f0))
            if len(c):
                pick.append(rng.choice(c, min(PER, len(c)), replace=False))
        rows = np.sort(np.concatenate(pick))
        if tag == "W48":
            fr_runs = np.load(f"{D}/cache/fullruns_W48.npz")
            sel = rng.choice(len(fr_runs["starts"]), 6, replace=False)
            rr, ri = [], []
            for k, i in enumerate(sel):
                r = np.arange(fr_runs["starts"][i], fr_runs["ends"][i] + 1)
                r = r[(fr[r] >= 0) & (fr[r] < T - 1) & (d["dones"][r] == 0)]
                rr.append(r)
                ri.append(np.full(len(r), k))
            run_rows, run_id = np.concatenate(rr), np.concatenate(ri)
        else:
            run_rows = np.zeros(0, int)
            run_id = np.zeros(0, int)
        allrows = np.unique(np.concatenate([rows, run_rows]))
        RID = dict(zip(run_rows.tolist(), run_id.tolist()))
        f = h5py.File(path, "r")
        c0 = np.empty((len(allrows), 286))
        c1 = np.empty((len(allrows), 286))
        a = np.empty((len(allrows), 29))
        for s0 in range(0, len(fr), 200_000):
            m = (allrows >= s0) & (allrows < s0 + 200_000)
            if m.any():
                r = allrows[m] - s0
                c0[m] = f["critic_observations"][s0:s0 + 200_000][r]
                c1[m] = f["next_critic_observations"][s0:s0 + 200_000][r]
                a[m] = f["actions"][s0:s0 + 200_000][r]
        f0 = fr[allrows]
        S0 = state(c0, f0, RT, PT, default)
        S1 = state(c1, f0 + 1, RT, PT, default)
        o = {f"{k}0": v for k, v in S0.items()}
        o.update({f"{k}1": v for k, v in S1.items()})
        for k in ("tau_p0", "tau_pm", "tau_r0", "tau_rm", "lean", "wp_true", "hand_lo_L", "hand_lo_R", "eid"):
            o[k] = d[k][allrows]
        o.update(rows=allrows, frame=f0, act=a, is_sample=np.isin(allrows, rows), is_run=np.isin(allrows, run_rows),
                 run_id=np.array([RID.get(r, -1) for r in allrows.tolist()]),
                 ref_q=mo["joint_pos"][:, 7:], ref_root=mo["joint_pos"][:, :7],
                 ref_body_pos=mo["body_pos_w"], ref_body_quat=mo["body_quat_w"], ref_body_names=np.array(bn))
        np.savez(f"{D}/cache/samples_{tag}.npz", **o)
        print(tag, len(rows), "sampled rows,", len(run_rows), "full-run rows", flush=True)


main()
