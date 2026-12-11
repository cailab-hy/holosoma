#!/usr/bin/env python3
"""Per-row features of an X2 largebox episode-data collection (hssim python, h5py).

usage: python -B extract.py TAG OUT_DIR      TAG in W48, CAP

Own reconstruction (pre-step critic obs c, clip frame f = motion_time_step - 100):
  E   = 6D(c[151:157])  ref-anchor(torso) orientation in robot torso frame -> R_rob = R_ref[f] E^T
  p_rob = p_ref[f] - R_rob c[157:160]
  body world = p_rob + R_rob c[244:286][i], body ori = R_rob 6D(c[160:244])[i]
  waist angles (bias-free) from pelvis-in-torso: R_torso_in_pelvis = B_pelvis^T = Rz(yaw) Ry(pitch) Rx(roll)
Validation (non-done rows whose next frame is in the clip): body-position error of the post-step state
  (next_critic_observations, clip frame of the next row) vs next_err_body_pos_max, as BadTracking computes it.
Commanded waist torque: tau = kp (a - (q - default_biased)) - kd qd, clipped at the effort limit; first substep from
  the pre-step state, mean over the 4 substeps with q, qd linearly interpolated to the post-step state.
"""

import os
import sys

import h5py
import numpy as np

REPO = "/home/cai/holosoma"
PRE, T = 100, 325
FIX = f"{REPO}/validation/results/x2_largebox_reference_fix/feetcom"
DS = {
    "W48": (f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5",
            f"{FIX}/orig_fixed/sub3_largebox_003_mj.npz", 48.0, 48.0),
    "CAP": (f"{REPO}/offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5",
            f"{FIX}/cap22_fixed/sub3_largebox_003_mj.npz", 24.0, 24.0),
}
TRACK = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
         "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
         "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"]
KP = {12: 114.8025118416253, 13: 40.0, 14: 40.0}
KD = {12: 7.308554895584207, 13: 5.0, 14: 5.0}
HEAD = np.array([0.00834773, 0.0, 0.408297])
CHUNK = 150_000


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


def mat2quat(R):  # -> wxyz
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
    """BadTracking body-position error for rows with clip frame fr."""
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


def main(tag, out):
    path, clip, lim_p, lim_r = DS[tag]
    from holosoma.config_values import robot
    R = robot.x2_ultra_29dof
    names = list(R.dof_names)
    default = np.array([R.init_state.default_joint_angles.get(n, 0.0) for n in names])
    mo = np.load(clip)
    bn = list(mo["body_names"])
    bidx = [bn.index(b) for b in TRACK]
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    PT = mo["body_pos_w"][:, bn.index("torso_link")].astype(np.float64)
    PB = mo["body_pos_w"][:, bidx].astype(np.float64)
    jp = mo["joint_pos"][:, 7:].astype(np.float64)

    f = h5py.File(path, "r")
    N = f["motion_time_step"].shape[0]
    S = {k: f[k][:] for k in ["motion_time_step", "episode_id", "next_global_step", "next_done_bad_tracking",
                             "next_done_motion_ends", "next_done_timeout", "dones", "truncations", "rewards",
                             "next_err_body_pos_max", "next_err_root_pos", "next_err_root_ori"]}
    eid = S["episode_id"]
    frame = (S["motion_time_step"] - PRE).astype(np.int16)
    same_next = np.r_[eid[1:] == eid[:-1], False]
    fnext = np.r_[frame[1:], 0].astype(np.int32)
    last = ~same_next
    ends = np.flatnonzero(last)
    starts = np.r_[0, ends[:-1] + 1]
    ep = np.repeat(np.arange(len(starts)), ends - starts + 1)
    kstep = (np.arange(N) - starts[ep]).astype(np.int32)
    start_frame = frame[starts][ep]

    o = {}
    def A(n, shape=(), dt=np.float32):
        o[n] = np.full((N,) + shape, np.nan, dt)
    for n in ["lean", "lean_s", "wp_true", "wr_true", "wy_true", "z_torso", "z_head", "hand_lo_L", "hand_lo_R",
              "elb_lo_L", "elb_lo_R", "z_knee_L", "z_knee_R", "z_wrist_L", "z_wrist_R", "z_elb_L", "z_elb_R",
              "foot_tilt_L", "foot_tilt_R", "heel_L", "toe_L", "heel_R", "toe_R", "z_pelvis",
              "tau_p0", "tau_pm", "tau_r0", "tau_rm", "tau_y0", "val_err", "lean_next"]:
        A(n)
    A("q15", (15,))
    A("qref15", (15,))
    A("qd3", (3,))
    A("a3", (3,))
    A("pel_pos", (3,))
    A("pel_quat", (4,))
    A("qarm", (14,))
    prev_ok = np.zeros(2)  # [n checked, max |prev action - action[t-1]|]
    nxt_ok = np.zeros(2)
    co, nco, act = f["critic_observations"], f["next_critic_observations"], f["actions"]
    for s0 in range(0, N, CHUNK):
        s1 = min(N, s0 + CHUNK)
        sl = slice(s0, s1)
        c = co[sl].astype(np.float64)
        nc = nco[sl].astype(np.float64)
        a = act[sl].astype(np.float64)
        n = s1 - s0
        fr = frame[sl].astype(np.int32)
        # action semantics: critic 'actions' term of row t is the action of row t-1 in the same episode
        sp = np.flatnonzero(same_next[s0:s1 - 1])
        if len(sp):
            d = np.abs(c[sp + 1, 0:29] - a[sp]).max()
            prev_ok += [len(sp), 0]
            prev_ok[1] = max(prev_ok[1], d)
            d2 = np.abs(c[sp + 1] - nc[sp]).max()
            nxt_ok += [len(sp), 0]
            nxt_ok[1] = max(nxt_ok[1], d2)
        qrel, qd = c[:, 35:64], c[:, 64:93]
        qref = c[:, 93:122]
        o["q15"][sl] = qrel[:, :15] + default[:15]
        o["qref15"][sl] = qref[:, :15]
        o["qarm"][sl] = qrel[:, 15:] + default[15:]
        o["qd3"][sl] = qd[:, 12:15]
        o["a3"][sl] = a[:, 12:15]
        # commanded torques
        nqrel, nqd = nc[:, 35:64], nc[:, 64:93]
        for j, lim, k0, km in ((13, lim_p, "tau_p0", "tau_pm"), (14, lim_r, "tau_r0", "tau_rm"), (12, 118.0, "tau_y0", None)):
            t0 = KP[j] * (a[:, j] - qrel[:, j]) - KD[j] * qd[:, j]
            o[k0][sl] = np.clip(t0, -lim, lim)
            if km:
                acc = 0
                for k in range(4):
                    u = k / 4
                    qq = qrel[:, j] + u * (nqrel[:, j] - qrel[:, j])
                    vv = qd[:, j] + u * (nqd[:, j] - qd[:, j])
                    acc = acc + np.clip(KP[j] * (a[:, j] - qq) - KD[j] * vv, -lim, lim)
                o[km][sl] = acc / 4
        # orientation features (all rows)
        B = six(c[:, 160:244].reshape(-1, 14, 6))
        M = np.swapaxes(B[:, 0], -1, -2)  # torso in pelvis = Rz Ry Rx
        o["wp_true"][sl] = np.arcsin(np.clip(-M[:, 2, 0], -1, 1))
        o["wr_true"][sl] = np.arctan2(M[:, 2, 1], M[:, 2, 2])
        o["wy_true"][sl] = np.arctan2(M[:, 1, 0], M[:, 0, 0])
        # in-clip reconstruction
        k = np.flatnonzero((fr >= 0) & (fr < T))
        if len(k):
            fk = fr[k]
            E = six(c[k, 151:157])
            posb = c[k, 157:160]
            bp = c[k, 244:286].reshape(-1, 14, 3)
            Rr = RT[fk] @ np.swapaxes(E, -1, -2)
            g = s0 + k
            o["lean"][g] = np.degrees(np.arccos(np.clip(Rr[:, 2, 2], -1, 1)))
            o["lean_s"][g] = o["lean"][g] * np.sign(-Rr[:, 2, 0])
            pt = PT[fk] - np.einsum("nij,nj->ni", Rr, posb)
            pw = pt[:, None] + np.einsum("nij,nbj->nbi", Rr, bp)  # (n,14,3)
            Rw = Rr[:, None] @ B[k]  # body world orientations
            o["z_torso"][g] = pt[:, 2]
            o["z_pelvis"][g] = pw[:, 0, 2]
            o["z_head"][g] = pt[:, 2] + Rr[:, 2] @ HEAD
            for side, wi, ei, ki, ai in (("L", 10, 9, 2, 3), ("R", 13, 12, 5, 6)):
                ends_h = [pw[:, wi, 2] + Rw[:, wi, 2, 2] * zz for zz in (-0.08, -0.14)]
                o["hand_lo_" + side][g] = np.minimum(*ends_h) - 0.044
                ends_e = [pw[:, ei, 2] + Rw[:, ei, 2] @ np.array([-0.015, 0, zz]) for zz in (-0.04, -0.1)]
                o["elb_lo_" + side][g] = np.minimum(*ends_e) - 0.046
                o["z_knee_" + side][g] = pw[:, ki, 2]
                o["z_wrist_" + side][g] = pw[:, wi, 2]
                o["z_elb_" + side][g] = pw[:, ei, 2]
                o["foot_tilt_" + side][g] = np.degrees(np.arccos(np.clip(Rw[:, ai, 2, 2], -1, 1)))
                o["heel_" + side][g] = pw[:, ai, 2] + Rw[:, ai, 2] @ np.array([-0.056, 0, -0.0582]) - 0.015
                o["toe_" + side][g] = pw[:, ai, 2] + Rw[:, ai, 2] @ np.array([0.132, 0, -0.0582]) - 0.015
            Rp = Rr @ B[k, 0]
            o["pel_pos"][g] = pw[:, 0]
            o["pel_quat"][g] = mat2quat(Rp)
        # validation on the post-step state of non-done rows with next frame in the clip
        nd = (S["dones"][sl] == 0) & same_next[sl]
        fnx = fnext[sl]
        v = np.flatnonzero(nd & (fnx >= 0) & (fnx < T))
        if len(v):
            En = six(nc[v, 151:157])
            Rn = RT[fnx[v]] @ np.swapaxes(En, -1, -2)
            err = body_err(Rn, nc[v, 157:160], nc[v, 244:286].reshape(-1, 14, 3), RT, PB, PT, fnx[v])
            o["val_err"][s0 + v] = err.max(1)
            o["lean_next"][s0 + v] = np.degrees(np.arccos(np.clip(Rn[:, 2, 2], -1, 1)))
        print(f"{tag} {s1}/{N}", flush=True)
    vm = ~np.isnan(o["val_err"])
    dv = np.abs(o["val_err"][vm] - S["next_err_body_pos_max"][vm])
    print(f"[valid] {tag}: recon body-pos error max vs next_err_body_pos_max on {vm.sum()} non-done in-clip rows: "
          f"|diff| p50 {np.median(dv):.2e} p99 {np.percentile(dv, 99):.2e} max {dv.max():.2e} m")
    print(f"[valid] {tag}: critic 'actions' (t) == actions (t-1): n {int(prev_ok[0])}, max |diff| {prev_ok[1]:.2e}; "
          f"next_critic (t) == critic (t+1): max |diff| {nxt_ok[1]:.2e}")
    np.savez(f"{out}/feat_{tag}.npz", frame=frame, eid=eid, gs=S["next_global_step"], kstep=kstep, start_frame=start_frame,
             dones=S["dones"], bad=S["next_done_bad_tracking"], mend=S["next_done_motion_ends"],
             tout=S["next_done_timeout"], rew=S["rewards"], err_bmax=S["next_err_body_pos_max"], same_next=same_next,
             ref_jp=jp, default=default, names=np.array(names), **o)
    print(f"{tag}: saved", flush=True)


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    main(sys.argv[1], sys.argv[2])
