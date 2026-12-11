#!/usr/bin/env python3
"""Stage A (hssim python, h5py): per-row state of a largebox collection.

usage: python -B extract.py TAG OUT_DIR          TAG in GM, W48, BASE, G1

light_<TAG>.npz : every in-clip row of the whole collection (clip frame f = motion_time_step - 100 in [0, 325)):
    lean, lowest point of each hand collision capsule / foot capsules above z = 0 (from the tracked-body poses in the
    critic obs + the reference torso pose at f; analytic capsule-plane distance = mj_geomDistance for a plane),
    waist pitch obs / action / velocity, flags, reward.
raw_<TAG>.npz   : late 40 % in-clip rows, full pre- and post-step state (as the earlier verifiers' extract.py) plus
    reward, action, previous action (critic obs [0:29]) and the post-step anchor obs [151:160] for the reward rebuild.
"""
import os
import sys

import h5py
import numpy as np

REPO = "/home/cai/holosoma"
FIX = f"{REPO}/validation/results/x2_largebox_reference_fix"
PRE, T = 100, 325
X2REF = f"{FIX}/feetcom/orig_fixed/sub3_largebox_003_mj.npz"
DS = {
    "GM": ("x2", f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_dataset.h5", X2REF),
    "HP": ("x2", f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_handw3.0_dataset.h5", X2REF),
    "W48": ("x2", f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5", X2REF),
    "BASE": ("x2", f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
             f"{REPO}/src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"),
    "G1": ("g1", f"{REPO}/offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
           f"{REPO}/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"),
}
HAND = {"x2": "wrist_roll_link", "g1": "wrist_yaw_link"}
# hand collision capsule in the hand body frame: (end0, end1, radius)   (MJCF == URDF cylinder -> capsule)
HCAP = {"x2": (np.array([0, 0, -0.08]), np.array([0, 0, -0.14]), 0.044),
        "g1": (np.array([0.05, 0, 0]), np.array([0.10, 0, 0]), 0.05)}
# foot capsules (ankle_roll_link frame): x range at the lowest row, z, radius
FCAP = {"x2": (np.array([[-0.056, 0, -0.0582], [0.132, 0, -0.0582], [-0.03, 0.045, -0.0582], [0.105, -0.045, -0.0582],
                         [-0.03, -0.045, -0.0582], [0.105, 0.045, -0.0582]]), 0.015),
        "g1": (np.array([[-0.054, 0, -0.025], [0.132, 0, -0.025], [0.05, 0.026, -0.025], [0.1, -0.026, -0.025],
                         [0.05, -0.026, -0.025], [0.1, 0.026, -0.025]]), 0.01)}
WP = {"x2": 13, "g1": 14}
CHUNK = 200_000


def track(rb):
    h = HAND[rb]
    return ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
            "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
            f"left_{h}", "right_shoulder_roll_link", "right_elbow_link", f"right_{h}"]


def qmat(q):  # wxyz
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


def mat2quat(R):
    w = np.sqrt(np.maximum(0, 1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.copysign(x, R[:, 2, 1] - R[:, 1, 2])
    y = np.copysign(y, R[:, 0, 2] - R[:, 2, 0])
    z = np.copysign(z, R[:, 1, 0] - R[:, 0, 1])
    q = np.stack([w, x, y, z], -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def pose(c, fr, RT, PT):
    E = six(c[:, 151:157])
    Rr = RT[fr] @ np.swapaxes(E, -1, -2)
    B0 = six(c[:, 160:166])
    pt = PT[fr] - np.einsum("nij,nj->ni", Rr, c[:, 157:160])
    pp = pt + np.einsum("nij,nj->ni", Rr, c[:, 244:247])
    return Rr, pt, pp, mat2quat(Rr @ B0)


def low_points(c, Rr, pt, rb):
    """lowest z of each hand capsule and each foot (capsule set) -> (n, 2), (n, 2)."""
    tr = track(rb)
    e0, e1, rh = HCAP[rb]
    fpts, rf = FCAP[rb]
    hz, fz = [], []
    for s in ("left", "right"):
        k = tr.index(f"{s}_{HAND[rb]}")
        Rb = Rr @ six(c[:, 160 + 6 * k:166 + 6 * k])
        pb = pt + np.einsum("nij,nj->ni", Rr, c[:, 244 + 3 * k:247 + 3 * k])
        z0 = pb[:, 2] + Rb[:, 2] @ e0
        z1 = pb[:, 2] + Rb[:, 2] @ e1
        hz.append(np.minimum(z0, z1) - rh)
        k = tr.index(f"{s}_ankle_roll_link")
        Rb = Rr @ six(c[:, 160 + 6 * k:166 + 6 * k])
        pb = pt + np.einsum("nij,nj->ni", Rr, c[:, 244 + 3 * k:247 + 3 * k])
        fz.append((pb[:, 2][:, None] + np.einsum("nj,pj->np", Rb[:, 2], fpts)).min(1) - rf)
    return np.stack(hz, 1), np.stack(fz, 1)


def main(tag, out, win=None):
    rb, path, clip = DS[tag]
    mo = np.load(clip)
    bn = list(mo["body_names"])
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    PT = mo["body_pos_w"][:, bn.index("torso_link")].astype(np.float64)
    wp = WP[rb]
    f = h5py.File(path, "r")
    N = f["motion_time_step"].shape[0]
    S = {k: f[k][:] for k in ["motion_time_step", "episode_id", "next_global_step", "next_done_bad_tracking",
                             "next_done_motion_ends", "next_done_timeout", "dones", "rewards", "next_err_body_pos_max"]}
    eid = S["episode_id"]
    frame = (S["motion_time_step"] - PRE).astype(np.int32)
    same_next = np.r_[eid[1:] == eid[:-1], False]
    ends = np.flatnonzero(~same_next)
    starts = np.r_[0, ends[:-1] + 1]
    ep = np.repeat(np.arange(len(starts)), ends - starts + 1)
    kstep = (np.arange(N) - starts[ep]).astype(np.int32)
    start_frame = frame[starts][ep]
    gs = S["next_global_step"]
    inclip = (frame >= 0) & (frame < T)
    late = gs >= np.quantile(gs, 0.6)
    if win is not None:  # raw rows from a global-step window instead of the late 40 %
        late = (gs >= win[0]) & (gs < win[1])
    selL = np.flatnonzero(inclip)
    selR = np.flatnonzero(inclip & late)
    print(f"{tag}: N {N}, in-clip rows {len(selL)}, late in-clip {len(selR)}", flush=True)
    L = {k: np.zeros((len(selL),) + s, np.float32) for k, s in (("lean", ()), ("hz", (2,)), ("fz", (2,)), ("wp_q", ()),
                                                               ("wp_a", ()), ("wp_qd", ()), ("pz", ()))}
    o = {k: np.zeros((len(selR),) + s, np.float32) for k, s in (
        ("pp", (3,)), ("pq", (4,)), ("Rt", (3, 3)), ("pt", (3,)), ("qo", (29,)), ("qd", (29,)), ("act", (29,)), ("pact", (29,)),
        ("w", (3,)), ("v", (3,)), ("bo", (84,)), ("bp", (42,)), ("anc", (9,)),
        ("npp", (3,)), ("npq", (4,)), ("nRt", (3, 3)), ("npt", (3,)), ("nqo", (29,)), ("nqd", (29,)), ("nw", (3,)), ("nv", (3,)),
        ("nbo", (84,)), ("nbp", (42,)), ("nanc", (9,)), ("hz", (2,)), ("fz", (2,)), ("nhz", (2,)))}
    co, nco, act = f["critic_observations"], f["next_critic_observations"], f["actions"]
    posL = posR = 0
    for s0 in range(0, N, CHUNK):
        s1 = min(N, s0 + CHUNK)
        kL = selL[(selL >= s0) & (selL < s1)] - s0
        if len(kL) == 0:
            continue
        cc = co[s0:s1]
        aa = act[s0:s1]
        c = cc[kL].astype(np.float64)
        fr = frame[s0 + kL]
        Rr, pt, pp, pq = pose(c, fr, RT, PT)
        hz, fz = low_points(c, Rr, pt, rb)
        g = slice(posL, posL + len(kL))
        L["lean"][g] = np.degrees(np.arccos(np.clip(Rr[:, 2, 2], -1, 1)))
        L["hz"][g], L["fz"][g] = hz, fz
        L["wp_q"][g], L["wp_a"][g], L["wp_qd"][g] = c[:, 35 + wp], aa[kL, wp], c[:, 64 + wp]
        L["pz"][g] = pp[:, 2]
        posL += len(kL)
        kR = selR[(selR >= s0) & (selR < s1)] - s0
        if len(kR):
            c = cc[kR].astype(np.float64)
            nc = nco[s0:s1][kR].astype(np.float64)
            fr = frame[s0 + kR]
            g = slice(posR, posR + len(kR))
            Rr, pt, pp, pq = pose(c, fr, RT, PT)
            o["Rt"][g], o["pt"][g], o["pp"][g], o["pq"][g] = Rr, pt, pp, pq
            o["hz"][g], o["fz"][g] = low_points(c, Rr, pt, rb)
            o["qo"][g], o["qd"][g], o["act"][g], o["pact"][g] = c[:, 35:64], c[:, 64:93], aa[kR], c[:, 0:29]
            o["w"][g], o["v"][g] = c[:, 29:32], c[:, 32:35]
            o["bo"][g], o["bp"][g], o["anc"][g] = c[:, 160:244], c[:, 244:286], c[:, 151:160]
            fn = np.minimum(fr + 1, T - 1)
            nR, npt, npp, npq = pose(nc, fn, RT, PT)
            o["nRt"][g], o["npt"][g], o["npp"][g], o["npq"][g] = nR, npt, npp, npq
            o["nhz"][g] = low_points(nc, nR, npt, rb)[0]
            o["nqo"][g], o["nqd"][g] = nc[:, 35:64], nc[:, 64:93]
            o["nw"][g], o["nv"][g] = nc[:, 29:32], nc[:, 32:35]
            o["nbo"][g], o["nbp"][g], o["nanc"][g] = nc[:, 160:244], nc[:, 244:286], nc[:, 151:160]
            posR += len(kR)
        print(f"{tag} {s1}/{N}", flush=True)
    common = dict(ref_q=mo["joint_pos"][:, 7:], ref_root=mo["joint_pos"][:, :7])
    sfx = "" if win is None else f"_{win[0]}_{win[1]}"
    if win is None:
      np.savez(f"{out}/light_{tag}.npz", rows=selL, frame=frame[selL], eid=eid[selL], kstep=kstep[selL],
             start_frame=start_frame[selL], gs=gs[selL], dones=S["dones"][selL], bad=S["next_done_bad_tracking"][selL],
             mend=S["next_done_motion_ends"][selL], tout=S["next_done_timeout"][selL], same_next=same_next[selL],
             rew=S["rewards"][selL], gs_q60=np.quantile(gs, 0.6), gs_max=gs.max(), **L, **common)
    np.savez(f"{out}/raw_{tag}{sfx}.npz", rows=selR, frame=frame[selR], eid=eid[selR], kstep=kstep[selR],
             start_frame=start_frame[selR], gs=gs[selR], dones=S["dones"][selR], bad=S["next_done_bad_tracking"][selR],
             mend=S["next_done_motion_ends"][selR], tout=S["next_done_timeout"][selR], same_next=same_next[selR],
             rew=S["rewards"][selR], err_bmax=S["next_err_body_pos_max"][selR], **o, **common)
    print(f"{tag}: saved", flush=True)


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    w = tuple(int(x) for x in sys.argv[3].split(":")) if len(sys.argv) > 3 else None
    main(sys.argv[1], sys.argv[2], w)
