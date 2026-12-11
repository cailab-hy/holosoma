#!/usr/bin/env python3
"""Stage B1 (hsretargeting python, mujoco): per-episode default-pose bias fit (as the thighsx verifier's biasfit.py).

usage: python -B biasfit.py TAG DIR [NPROC]
critic joint obs = q - (default + b_env), b_env ~ U(-0.025, 0.025) per joint, constant within an episode. The 14 tracked-body
poses in the torso frame (critic [160:286]) fix all 29 joints: per episode b = argmin sum_rows ||FK(obs + default + b) -
observed||  (Gauss-Newton, finite differences, up to 8 rows per episode).
"""
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

TAG, D = sys.argv[1], sys.argv[2]
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 12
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
PW = 3.0
NB = [i for i, b in enumerate(TRACK) if b != "torso_link"]


def six(x):
    mm = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1 = mm[..., 0] / np.linalg.norm(mm[..., 0], axis=-1, keepdims=True)
    c2 = mm[..., 1] - (c1 * mm[..., 1]).sum(-1, keepdims=True) * c1
    c2 /= np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


def work(args):
    lo, hi = args
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    BID = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in TRACK])[NB]
    TID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    def fk(q):
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[7:] = q
        mujoco.mj_kinematics(m, d)
        Rt = d.xmat[TID].reshape(3, 3)
        R = d.xmat[BID].reshape(-1, 3, 3)
        return np.einsum("ji,bjk->bik", Rt, R), (d.xpos[BID] - d.xpos[TID]) @ Rt

    def resid(q, Ro, po):
        R, p = fk(q)
        A = np.einsum("bji,bjk->bik", Ro, R)
        r = 0.5 * np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1)
        return np.concatenate([r.ravel(), PW * (p - po).ravel()]), np.abs(r).max(), np.linalg.norm(p - po, axis=1).max()

    z = np.load(f"{D}/cache/raw_{TAG}.npz")
    eid = z["eid"]
    ue = np.unique(eid)[lo:hi]
    order = np.argsort(eid, kind="stable")
    se = eid[order]
    qo, bo, bp = z["qo"], z["bo"], z["bp"]
    rng = np.random.default_rng(lo)
    B = np.zeros((len(ue), 29))
    pre_pos, post_pos, post_rot = [], [], []
    for e, ev in enumerate(ue):
        idx = order[np.searchsorted(se, ev):np.searchsorted(se, ev, "right")]
        if len(idx) > 8:
            idx = np.sort(rng.choice(idx, 8, replace=False))
        Ro = six(bo[idx].reshape(-1, 14, 6))[:, NB]
        po = bp[idx].reshape(-1, 14, 3)[:, NB].astype(np.float64)
        q0 = qo[idx].astype(np.float64) + DEFAULT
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
    return ue, B, np.array(pre_pos), np.array(post_pos), np.array(post_rot)


if __name__ == "__main__":
    ne = len(np.unique(np.load(f"{D}/cache/raw_{TAG}.npz")["eid"]))
    cuts = np.linspace(0, ne, 4 * NPROC + 1).astype(int)
    with Pool(NPROC) as p:
        parts = p.map(work, list(zip(cuts[:-1], cuts[1:])))
    ue = np.concatenate([x[0] for x in parts])
    B = np.concatenate([x[1] for x in parts])
    pre_pos, post_pos, post_rot = (np.concatenate([x[i] for x in parts]) for i in (2, 3, 4))
    print(f"[biasfit] {TAG}: {len(ue)} episodes; FK body-pos residual max per row before p50 {1000*np.median(pre_pos):.2f} "
          f"p99 {1000*np.percentile(pre_pos, 99):.2f} mm -> after p50 {1000*np.median(post_pos):.3f} p99 "
          f"{1000*np.percentile(post_pos, 99):.3f} max {1000*post_pos.max():.3f} mm; rot residual after p99 "
          f"{np.degrees(np.percentile(post_rot, 99)):.4f} deg", flush=True)
    print(f"[biasfit] {TAG}: |b| p50 {np.degrees(np.median(np.abs(B))):.2f} max {np.degrees(np.abs(B).max()):.2f} deg "
          f"(U(-1.43, 1.43): p50 0.72, max 1.43); share |b| > 1.5 deg {np.mean(np.abs(B) > np.radians(1.5)):.4f}", flush=True)
    np.savez(f"{D}/cache/bias_{TAG}.npz", eids=ue, bias=B, post_pos=post_pos, pre_pos=pre_pos)
