#!/usr/bin/env python3
"""Stage 1 (hssim python, h5py): per-row raw state of the late-40% in-clip rows of an X2 largebox collection.

usage: python -B extract.py TAG OUT_DIR        TAG in THX, CAP, W48

Reconstruction (pre-step critic obs c, clip frame f = motion_time_step - 100):
  E = 6D(c[151:157]) ref-anchor(torso) orientation in robot torso frame -> R_torso = R_ref[f] E^T
  p_torso = p_ref[f] - R_torso c[157:160]; pelvis = torso pose + c[244:247] / 6D(c[160:166])
Validation: post-step state (next_critic_observations, frame f+1) of non-done rows whose next row is the same episode
  -> BadTracking body-position error vs next_err_body_pos_max.
Saved per row (float32): pelvis pose, torso rot, joint obs (q - default_biased), qd, action, base w / v, tracked-body
  6D + positions in the torso frame (for the per-episode bias fit in stage 2), and the same for the post-step state.
"""
import os
import sys

import h5py
import numpy as np

REPO = "/home/cai/holosoma"
FIX = f"{REPO}/validation/results/x2_largebox_reference_fix"
PRE, T = 100, 325
DS = {
    "THX": (f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5",
            f"{FIX}/thighs/sub3_largebox_003_mj.npz"),
    "CAP": (f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5",
            f"{FIX}/feetcom/cap22_fixed/sub3_largebox_003_mj.npz"),
    "W48": (f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5",
            f"{FIX}/feetcom/orig_fixed/sub3_largebox_003_mj.npz"),
}
TRACK = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
         "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
         "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"]
CHUNK = 200_000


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


def body_err(Rr, posb, bp, RT, PB, PT, fr):
    Rref = RT[fr]
    M = Rr @ np.swapaxes(Rref, -1, -2)
    yaw = np.arctan2(M[:, 1, 0], M[:, 0, 0])
    cz, sz = np.cos(yaw), np.sin(yaw)
    rel = PB[fr] - PT[fr][:, None]
    tx = cz[:, None] * rel[..., 0] - sz[:, None] * rel[..., 1]
    ty = sz[:, None] * rel[..., 0] + cz[:, None] * rel[..., 1]
    dz = np.einsum("nj,nj->n", Rr[:, 2], posb)
    tgt = np.stack([tx, ty, rel[..., 2] + dz[:, None]], -1)
    rob = np.einsum("nij,nbj->nbi", Rr, bp)
    return np.linalg.norm(tgt - rob, axis=-1)


def pose(c, fr, RT, PT):
    E = six(c[:, 151:157])
    Rr = RT[fr] @ np.swapaxes(E, -1, -2)
    B0 = six(c[:, 160:166])
    pt = PT[fr] - np.einsum("nij,nj->ni", Rr, c[:, 157:160])
    pp = pt + np.einsum("nij,nj->ni", Rr, c[:, 244:247])
    return Rr, pt, pp, mat2quat(Rr @ B0)


def main(tag, out):
    path, clip = DS[tag]
    mo = np.load(clip)
    bn = list(mo["body_names"])
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    PT = mo["body_pos_w"][:, bn.index("torso_link")].astype(np.float64)
    PB = mo["body_pos_w"][:, [bn.index(b) for b in TRACK]].astype(np.float64)
    f = h5py.File(path, "r")
    N = f["motion_time_step"].shape[0]
    S = {k: f[k][:] for k in ["motion_time_step", "episode_id", "next_global_step", "next_done_bad_tracking",
                             "next_done_motion_ends", "next_done_timeout", "dones", "truncations",
                             "next_err_body_pos_max"]}
    eid = S["episode_id"]
    frame = (S["motion_time_step"] - PRE).astype(np.int32)
    same_next = np.r_[eid[1:] == eid[:-1], False]
    ends = np.flatnonzero(~same_next)
    starts = np.r_[0, ends[:-1] + 1]
    ep = np.repeat(np.arange(len(starts)), ends - starts + 1)
    kstep = (np.arange(N) - starts[ep]).astype(np.int32)
    start_frame = frame[starts][ep]
    gs = S["next_global_step"]
    late = gs >= np.quantile(gs, 0.6)
    sel = np.flatnonzero(late & (frame >= 0) & (frame < T))
    n = len(sel)
    print(f"{tag}: N {N}, late in-clip rows {n}, episodes {len(np.unique(eid[sel]))}", flush=True)
    o = {k: np.zeros((n,) + s, np.float32) for k, s in (
        ("pp", (3,)), ("pq", (4,)), ("Rt", (3, 3)), ("pt", (3,)), ("qo", (29,)), ("qd", (29,)), ("act", (29,)),
        ("w", (3,)), ("v", (3,)), ("bo", (84,)), ("bp", (42,)), ("ref", (29,)),
        ("npp", (3,)), ("npq", (4,)), ("nqo", (29,)), ("nqd", (29,)), ("nw", (3,)), ("nv", (3,)), ("nbo", (84,)), ("nbp", (42,)))}
    val = np.full(n, np.nan, np.float32)
    co, nco, act = f["critic_observations"], f["next_critic_observations"], f["actions"]
    pos = 0
    for s0 in range(0, N, CHUNK):
        s1 = min(N, s0 + CHUNK)
        k = sel[(sel >= s0) & (sel < s1)] - s0
        if len(k) == 0:
            continue
        c = co[s0:s1][k].astype(np.float64)
        nc = nco[s0:s1][k].astype(np.float64)
        a = act[s0:s1][k]
        fr = frame[s0 + k]
        g = slice(pos, pos + len(k))
        Rr, pt, pp, pq = pose(c, fr, RT, PT)
        o["Rt"][g], o["pt"][g], o["pp"][g], o["pq"][g] = Rr, pt, pp, pq
        o["qo"][g], o["qd"][g], o["act"][g] = c[:, 35:64], c[:, 64:93], a
        o["w"][g], o["v"][g] = c[:, 29:32], c[:, 32:35]
        o["bo"][g], o["bp"][g], o["ref"][g] = c[:, 160:244], c[:, 244:286], c[:, 93:122]
        fn = np.minimum(fr + 1, T - 1)
        _, _, npp, npq = pose(nc, fn, RT, PT)
        o["npp"][g], o["npq"][g] = npp, npq
        o["nqo"][g], o["nqd"][g] = nc[:, 35:64], nc[:, 64:93]
        o["nw"][g], o["nv"][g] = nc[:, 29:32], nc[:, 32:35]
        o["nbo"][g], o["nbp"][g] = nc[:, 160:244], nc[:, 244:286]
        # validation: non-done rows, next row same episode, next frame in clip
        r = s0 + k
        vm = (S["dones"][r] == 0) & same_next[r] & (fr + 1 < T)
        if vm.any():
            En = six(nc[vm, 151:157])
            Rn = RT[fr[vm] + 1] @ np.swapaxes(En, -1, -2)
            err = body_err(Rn, nc[vm, 157:160], nc[vm, 244:286].reshape(-1, 14, 3), RT, PB, PT, fr[vm] + 1)
            val[pos + np.flatnonzero(vm)] = err.max(1)
        pos += len(k)
        print(f"{tag} {s1}/{N}", flush=True)
    vm = ~np.isnan(val)
    dv = np.abs(val[vm] - S["next_err_body_pos_max"][sel][vm])
    print(f"[valid] {tag}: recon body-pos error max vs next_err_body_pos_max on {vm.sum()} non-done rows: |diff| p50 "
          f"{np.median(dv):.2e} p99 {np.percentile(dv, 99):.2e} max {dv.max():.2e} m", flush=True)
    # reference joint obs vs clip joint_pos (checks the ref-joint layout)
    dj = np.abs(o["ref"] - mo["joint_pos"][frame[sel], 7:]).max()
    print(f"[valid] {tag}: critic ref joint pos [93:122] vs clip joint_pos[f]: max |diff| {dj:.2e} rad", flush=True)
    np.savez(f"{out}/raw_{tag}.npz", rows=sel, frame=frame[sel], eid=eid[sel], kstep=kstep[sel], start_frame=start_frame[sel],
             gs=gs[sel], dones=S["dones"][sel], bad=S["next_done_bad_tracking"][sel], mend=S["next_done_motion_ends"][sel],
             tout=S["next_done_timeout"][sel], same_next=same_next[sel], err_bmax=S["next_err_body_pos_max"][sel], val=val,
             ref_q=mo["joint_pos"][:, 7:], ref_root=mo["joint_pos"][:, :7], **o)
    print(f"{tag}: saved", flush=True)


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    main(sys.argv[1], sys.argv[2])
