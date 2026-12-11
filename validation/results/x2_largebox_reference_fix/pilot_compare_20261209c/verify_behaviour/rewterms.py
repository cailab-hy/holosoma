#!/usr/bin/env python3
"""Reward rebuild helpers (numpy).  terms(tag_raw, robot, n) -> dict of per-row raw terms and the predicted reward.

reward = dt * sum_k w_k r_k  (dt = 0.02; weights of the *_fast_sac episode-data presets, identical for G1 and X2):
  gpos 1.0 exp(-|p_ref - p_robot|^2 / 0.3^2)        anchor = torso_link;  |.| = |critic' [157:160]|
  gori 0.5 exp(-ang^2 / 0.4^2)                      ang of the 6D critic' [151:157]
  bpos 2.0 exp(-mean_b |e_b|^2 / 0.3^2)              14 tracked bodies, reference re-anchored (yaw, height) to the robot torso
  bori 1.0 exp(-mean_b ang_b^2 / 0.4^2)
  lin  1.0 exp(-mean_b |v_ref - v|^2 / 1.0^2)        world body linear velocities (MuJoCo, post-step state)
  ang  1.0 exp(-mean_b |w_ref - w|^2 / 3.14^2)
  action_rate -1.0 sum (a_t - a_{t-1})^2             a_{t-1} = critic obs [0:29] (last action)
  limits_dof_pos -100 sum out-of-soft-range (0.9 x hard range, post-step q)
  undesired_contacts -0.5 x count of non-exempt bodies with contact force > 1 N (not rebuildable: residual)
Post-step state vs reference frame f + 1 (the command advances before the reward).
"""
import numpy as np

DT = 0.02
W = dict(gpos=1.0, gori=0.5, bpos=2.0, bori=1.0, lin=1.0, ang=1.0)
LIM = {
    "x2": (np.array([-2.704, -0.235, -1.684, 0.0, -0.803, -0.262, -2.704, -2.906, -3.43, 0.0, -0.803, -0.2625, -3.43, -0.314, -0.488, -3.08,
                     -0.061, -2.556, -2.3556, -2.556, -0.558, -1.571, -3.08, -2.993, -2.556, -2.3556, -2.556, -0.558, -0.724]),
           np.array([2.556, 2.906, 3.43, 2.4073, 0.453, 0.262, 2.556, 0.235, 1.684, 2.4073, 0.453, 0.2625, 2.382, 0.314, 0.488, 2.04, 2.993,
                     2.556, 0.0, 2.556, 0.558, 0.724, 2.04, 0.061, 2.556, 0.0, 2.556, 0.558, 1.571])),
    "g1": (np.array([-2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618, -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618, -2.618,
                     -0.52, -0.52, -3.0892, -1.5882, -2.618, -1.0472, -1.972222054, -1.61443, -1.61443, -3.0892, -2.2515, -2.618, -1.0472,
                     -1.972222054, -1.61443, -1.61443]),
           np.array([2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618, 2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618, 2.618, 0.52, 0.52, 2.6704,
                     2.2515, 2.618, 2.0944, 1.972222054, 1.61443, 1.61443, 2.6704, 1.5882, 2.618, 2.0944, 1.972222054, 1.61443, 1.61443])),
}
HAND = {"x2": "wrist_roll_link", "g1": "wrist_yaw_link"}


def qmat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def six(x):
    m = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1 = m[..., 0] / np.linalg.norm(m[..., 0], axis=-1, keepdims=True)
    c2 = m[..., 1] - (c1 * m[..., 1]).sum(-1, keepdims=True) * c1
    c2 /= np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


def rot_angle(R):
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def track(rb):
    h = HAND[rb]
    return ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            f"left_{h}", "right_shoulder_roll_link", "right_elbow_link", f"right_{h}"]


def terms(z, mj, rb, ref_path, n=None, vel="o"):
    """z: raw npz dict-like, mj: mjfeat npz dict-like; rows [0, n)."""
    n = n or len(mj["lean"])
    mo = np.load(ref_path)
    bn = list(mo["body_names"])
    tr = track(rb)
    ti = [bn.index(b) for b in tr]
    RB = qmat(mo["body_quat_w"][:, ti].astype(np.float64))  # (T,14,3,3)
    PB = mo["body_pos_w"][:, ti].astype(np.float64)
    VL = mo["body_lin_vel_w"][:, ti].astype(np.float64)
    VA = mo["body_ang_vel_w"][:, ti].astype(np.float64)
    k7 = tr.index("torso_link")
    T = len(PB)
    fr = np.minimum(z["frame"][:n].astype(int) + 1, T - 1)
    nanc = z["nanc"][:n].astype(np.float64)
    nR = z["nRt"][:n].astype(np.float64)
    out = {}
    out["gpos"] = np.exp(-np.sum(nanc[:, 6:9] ** 2, 1) / 0.09)
    out["e_gpos"] = np.linalg.norm(nanc[:, 6:9], axis=1)
    ang = rot_angle(six(nanc[:, 0:6]))
    out["gori"] = np.exp(-ang ** 2 / 0.16)
    out["e_gori"] = np.degrees(ang)
    # relative body position / orientation
    Rref = RB[fr, k7]
    M = nR @ np.swapaxes(Rref, -1, -2)
    yaw = np.arctan2(M[:, 1, 0], M[:, 0, 0])
    cz, sz = np.cos(yaw), np.sin(yaw)
    Ry = np.zeros((n, 3, 3))
    Ry[:, 0, 0], Ry[:, 0, 1], Ry[:, 1, 0], Ry[:, 1, 1], Ry[:, 2, 2] = cz, -sz, sz, cz, 1
    rel = PB[fr] - PB[fr, k7][:, None]
    dz = np.einsum("nj,nj->n", nR[:, 2], nanc[:, 6:9])  # ref torso z - robot torso z
    tgt = np.einsum("nij,nbj->nbi", Ry, rel)
    tgt[..., 2] = rel[..., 2] + dz[:, None]
    bp = z["nbp"][:n].reshape(-1, 14, 3).astype(np.float64)
    rob = np.einsum("nij,nbj->nbi", nR, bp)
    e = np.linalg.norm(tgt - rob, axis=-1)
    out["e_body"] = e
    out["bpos"] = np.exp(-np.mean(e ** 2, 1) / 0.09)
    Rrel = np.einsum("nij,nbjk->nbik", Ry, RB[fr])
    Rrob = np.einsum("nij,nbjk->nbik", nR, six(z["nbo"][:n].reshape(-1, 14, 6)))
    a = rot_angle(np.einsum("nbji,nbjk->nbik", Rrel, Rrob))
    out["e_bori"] = np.degrees(a)
    out["bori"] = np.exp(-np.mean(a ** 2, 1) / 0.16)
    vl = mj["vlin_" + vel][:n].astype(np.float64)
    va = mj["vang"][:n].astype(np.float64)
    out["lin"] = np.exp(-np.mean(np.sum((VL[fr] - vl) ** 2, -1), 1) / 1.0)
    out["ang"] = np.exp(-np.mean(np.sum((VA[fr] - va) ** 2, -1), 1) / 3.14 ** 2)
    out["arate"] = np.sum((z["act"][:n].astype(np.float64) - z["pact"][:n].astype(np.float64)) ** 2, 1)
    lo, hi = LIM[rb]
    mid, rng = (lo + hi) / 2, hi - lo
    slo, shi = mid - 0.45 * rng, mid + 0.45 * rng
    nq = mj["nq"][:n].astype(np.float64)
    out["lim"] = np.sum(np.clip(slo - nq, 0, None) + np.clip(nq - shi, 0, None), 1)
    out["lim_wp"] = (np.clip(slo - nq, 0, None) + np.clip(nq - shi, 0, None))[:, 13 if rb == "x2" else 14]
    out["track"] = DT * sum(W[k] * out[k] for k in W)
    out["pred"] = out["track"] - DT * out["arate"] - DT * 100 * out["lim"]
    out["resid"] = z["rew"][:n].astype(np.float64) - out["pred"]
    return out
