#!/usr/bin/env python3
"""Stage 2a (hsretargeting python, mujoco): per-episode default-pose bias fit.

usage: python -B biasfit.py TAG DIR

The critic joint obs is q - (default + bias_env) with bias_env ~ U(-0.025, 0.025) per joint (setup_dof_pos_bias), constant
within an episode. The 14 tracked-body orientations / positions in the torso frame (critic [160:286]) fix all 29 joints, so
per episode: b = argmin sum_rows || FK(obs + default + b) - observed body poses || (Gauss-Newton, finite differences,
up to 8 rows per episode). Saves b per episode and the pre/post fit FK residuals.
"""
import sys

import mujoco
import numpy as np

D = sys.argv[2]
TAG = sys.argv[1]
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
TRACK = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
         "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
         "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"]
DEFAULT = np.zeros(29)
DEFAULT[[0, 6]] = -0.312
DEFAULT[[3, 9]] = 0.669
DEFAULT[[4, 10]] = -0.363
DEFAULT[[15, 22]] = 0.2
DEFAULT[16], DEFAULT[23] = 0.2, -0.2
DEFAULT[[18, 25]] = -0.3
PW = 3.0  # position weight (1/m), ~ a 0.33 m lever
NB = [i for i, b in enumerate(TRACK) if b != "torso_link"]

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
BID = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in TRACK])[NB]
TID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")


def six(x):
    mm = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1 = mm[..., 0] / np.linalg.norm(mm[..., 0], axis=-1, keepdims=True)
    c2 = mm[..., 1] - (c1 * mm[..., 1]).sum(-1, keepdims=True) * c1
    c2 /= np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


def fk(q):
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    d.qpos[7:] = q
    mujoco.mj_kinematics(m, d)
    Rt = d.xmat[TID].reshape(3, 3)
    R = d.xmat[BID].reshape(-1, 3, 3)
    return np.einsum("ji,bjk->bik", Rt, R), (d.xpos[BID] - d.xpos[TID]) @ Rt


def resid(q, Ro, po):
    R, p = fk(q)
    A = np.einsum("bji,bjk->bik", Ro, R)  # Robs^T Rfk
    r = 0.5 * np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1)
    return np.concatenate([r.ravel(), PW * (p - po).ravel()]), np.abs(r).max(), np.linalg.norm(p - po, axis=1).max()


def main():
    z = np.load(f"{D}/cache/raw_{TAG}.npz")
    eid, qo, bo, bp = z["eid"], z["qo"].astype(np.float64), z["bo"], z["bp"]
    ue, first = np.unique(eid, return_index=True)
    order = np.argsort(eid, kind="stable")
    bounds = np.r_[np.searchsorted(eid[order], ue), len(eid)]
    rng = np.random.default_rng(0)
    B = np.zeros((len(ue), 29))
    pre_pos, post_pos, post_rot, nrow = [], [], [], []
    for e in range(len(ue)):
        idx = order[bounds[e]:bounds[e + 1]]
        if len(idx) > 8:
            idx = np.sort(rng.choice(idx, 8, replace=False))
        Ro = six(bo[idx].reshape(-1, 14, 6))[:, NB]
        po = bp[idx].reshape(-1, 14, 3)[:, NB].astype(np.float64)
        q0 = qo[idx] + DEFAULT
        b = np.zeros(29)
        for it in range(3):
            rs, Js = [], []
            for k in range(len(idx)):
                r0, ra, pa = resid(q0[k] + b, Ro[k], po[k])
                if it == 0:
                    pre_pos.append(pa)
                J = np.empty((len(r0), 29))
                for j in range(29):
                    dq = np.zeros(29)
                    dq[j] = 1e-5
                    J[:, j] = (resid(q0[k] + b + dq, Ro[k], po[k])[0] - r0) / 1e-5
                rs.append(r0)
                Js.append(J)
            step = np.linalg.lstsq(np.vstack(Js), -np.concatenate(rs), rcond=None)[0]
            b += step
            if np.abs(step).max() < 1e-6:
                break
        for k in range(len(idx)):
            _, ra, pa = resid(q0[k] + b, Ro[k], po[k])
            post_rot.append(ra)
            post_pos.append(pa)
        B[e] = b
        nrow.append(len(idx))
        if e % 500 == 0:
            print(TAG, e, len(ue), flush=True)
    pre_pos, post_pos, post_rot = map(np.array, (pre_pos, post_pos, post_rot))
    print(f"[biasfit] {TAG}: {len(ue)} episodes, {np.sum(nrow)} rows; FK body-pos residual max per row (torso frame) "
          f"before p50 {1000*np.median(pre_pos):.2f} p99 {1000*np.percentile(pre_pos, 99):.2f} mm -> after p50 "
          f"{1000*np.median(post_pos):.3f} p99 {1000*np.percentile(post_pos, 99):.3f} max {1000*post_pos.max():.3f} mm; "
          f"rot residual after p99 {np.degrees(np.percentile(post_rot, 99)):.4f} deg", flush=True)
    print(f"[biasfit] {TAG}: fitted bias |b| p50 {np.degrees(np.median(np.abs(B))):.2f} max {np.degrees(np.abs(B).max()):.2f} deg "
          f"(expected U(-1.43, 1.43) deg: p50 0.72, max 1.43); share of |b| > 1.5 deg {np.mean(np.abs(B) > np.radians(1.5)):.4f}", flush=True)
    np.savez(f"{D}/cache/bias_{TAG}.npz", eids=ue, bias=B, post_pos=post_pos, pre_pos=pre_pos)


main()
