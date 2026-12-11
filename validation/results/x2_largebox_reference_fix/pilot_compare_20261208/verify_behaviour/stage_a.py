#!/usr/bin/env python3
"""Stage A (hssim python): per-row features of the largebox collections with independent orientation signals.

For every row (pre-step critic obs) of each dataset:
  lean_rec   torso lean from the reconstruction R_rob = R_ref_torso[frame] E^T  (as in pilot_compare.py)
  lean_feet  torso lean assuming the feet are flat: world up in the torso frame = ankle_roll z axis (robot_body_ori_b)
  tilt_foot  foot tilt in the reconstruction (should be ~0 if the reconstruction is right and the feet are flat)
  lean_gyro  torso lean from integrating base_ang_vel (pelvis gyro), initialised either standing at frame -1 with
             feet-flat (independent of E) or at the first in-clip row from the reconstruction (reset state)
  heights (rec), feet-based heights, arm-knee distances (torso frame, orientation free), joints, joint errors
For terminal rows: termination cause from next_critic_observations + the clip at frame+1, validated against
  next_err_root_pos / next_err_body_pos_max recorded by the sim.
usage: python -B stage_a.py OUT_DIR [TAG ...]
"""

import os
import sys

import h5py
import numpy as np

REPO = "/home/cai/holosoma"
PRE, T, DT = 100, 325, 0.02
X2_ORIG = "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
FIX = "validation/results/x2_largebox_reference_fix/feetcom"
DS = {
    # tag: robot, h5, clip, (pos thr, ori thr, body thr)
    "BASE": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5", X2_ORIG, (0.5, 0.8, 0.25)),
    "CAP": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5",
            f"{FIX}/cap22_fixed/sub3_largebox_003_mj.npz", (0.5, 0.8, 0.25)),
    "G1S": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1like_fc_handw3.0_ori1.05_body0.5_dataset.h5",
            f"{FIX}/orig_fixed/sub3_largebox_003_mj.npz", (0.5, 1.05, 0.5)),
    "G1": ("g1", "offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
           "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz", (0.5, 0.8, 0.25)),
}
BODIES = {
    "x2": ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"],
}
BODIES["g1"] = [b.replace("wrist_roll", "wrist_yaw") for b in BODIES["x2"]]
TERM = [3, 6, 10, 13]  # ankles, wrists
CHUNK = 200_000


def qmat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def six(x):
    m = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1, c2 = m[..., 0], m[..., 1]
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = c2 - (c1 * c2).sum(-1, keepdims=True) * c1
    c2 = c2 / np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


def deg_from_cos(c):
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def rodrigues(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = v / np.maximum(th, 1e-12)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K


def rot_to_up(u):
    """rotation R with R u = e_z (minimal)."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    ax = np.cross(u, np.array([0.0, 0.0, 1.0]))
    s = np.linalg.norm(ax, axis=-1, keepdims=True)
    ang = np.arctan2(s, u[..., 2:3])
    return rodrigues(ax / np.maximum(s, 1e-12) * ang)


def run(tag, out):
    rb, path, clip, (thr_pos, thr_ori, thr_body) = DS[tag]
    from holosoma.config_values import robot
    R = robot.g1_29dof if rb == "g1" else robot.x2_ultra_29dof
    names = list(R.dof_names)
    default = np.array([R.init_state.default_joint_angles.get(n, 0.0) for n in names], np.float32)
    J = {n: names.index(n) for n in names}
    jsel = ["waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
            "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
            "left_hip_roll_joint", "right_hip_roll_joint", "left_elbow_joint", "right_elbow_joint",
            "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
    jidx = np.array([J[n] for n in jsel])

    mo = np.load(os.path.join(REPO, clip))
    bn = list(mo["body_names"])
    bidx = [bn.index(b) for b in BODIES[rb]]
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    PT = mo["body_pos_w"][:, bn.index("torso_link")].astype(np.float64)
    PB = mo["body_pos_w"][:, bidx].astype(np.float64)  # (325,14,3)
    lean_ref_f = deg_from_cos(RT[:, 2, 2])
    ankle_h0 = float(np.median(PB[:, [3, 6], 2]))

    f = h5py.File(os.path.join(REPO, path), "r")
    N = int(os.environ.get("LIMIT", f["motion_time_step"].shape[0]))
    col = {k: f[k][:N] for k in ["motion_time_step", "episode_id", "next_global_step", "next_done_bad_tracking",
                                "next_done_motion_ends", "dones", "next_err_root_pos", "next_err_root_ori",
                                "next_err_body_pos_max", "rewards"]}
    ts = col["motion_time_step"]
    frame = (ts - PRE).astype(np.int32)
    eid = col["episode_id"]
    last = np.r_[eid[1:] != eid[:-1], True]
    ends = np.flatnonzero(last)
    starts = np.r_[0, ends[:-1] + 1]
    ep = np.repeat(np.arange(len(starts)), ends - starts + 1)
    kstep = np.arange(N) - starts[ep]
    start_frame = frame[starts][ep]
    inclip = (frame >= 0) & (frame < T)

    F = {}
    def alloc(name, shape=(), dtype=np.float32, fill=np.nan):
        F[name] = np.full((N,) + shape, fill, dtype)
    for n in ["lean_rec", "lean_rec_signed", "lean_feetL", "lean_feetR", "tilt_footL", "tilt_footR", "pelvis_lean_rec",
              "z_torso", "z_pelvis", "z_wristL", "z_wristR", "z_elbowL", "z_elbowR", "z_kneeL", "z_kneeR",
              "zf_wristL", "zf_wristR", "zf_elbowL", "zf_elbowR", "zf_torso", "zf_pelvis",
              "d_arm_knee", "d_wrist_knee", "d_elbow_knee", "lean_ref",
              "e_pos", "e_ori", "e_ankle", "e_wrist", "e_bodymax", "e_rootori"]:
        alloc(n)
    alloc("q", (len(jsel),))
    alloc("qerr", (len(jsel),))
    alloc("w", (3,))
    alloc("Bp", (3, 3))
    alloc("uF", (3,))
    alloc("Rrob", (3, 3))
    alloc("pp", (3,))
    alloc("q29", (29,))
    # terminal analysis
    term_rows = np.flatnonzero(col["dones"].astype(bool))
    TR = {k: np.full(len(term_rows), np.nan, np.float32) for k in
          ["pos", "ori", "lean_rob", "lean_ref", "ankle", "wrist", "bodymax", "bodymax_sim", "pos_sim"]}
    TR["argmax_body"] = np.full(len(term_rows), -1, np.int16)

    co, nco = f["critic_observations"], f["next_critic_observations"]
    for s0 in range(0, N, CHUNK):
        s1 = min(s0 + CHUNK, N)
        c = co[s0:s1].astype(np.float64)
        fr = frame[s0:s1]
        ic = inclip[s0:s1]
        sl = slice(s0, s1)
        E = six(c[:, 151:157])
        posb = c[:, 157:160]
        B = six(c[:, 160:244].reshape(-1, 14, 6))
        bp = c[:, 244:286].reshape(-1, 14, 3)
        q = c[:, 35:64] + default
        qref = c[:, 93:122]
        F["q29"][sl] = q
        F["q"][sl] = q[:, jidx]
        F["qerr"][sl] = (q - qref)[:, jidx]
        F["w"][sl] = c[:, 29:32]
        F["Bp"][sl] = B[:, 0]
        uL, uR = B[:, 3, :, 2], B[:, 6, :, 2]
        uF = uL + uR
        uF /= np.linalg.norm(uF, axis=-1, keepdims=True)
        F["uF"][sl] = uF
        F["lean_feetL"][sl] = deg_from_cos(uL[:, 2])
        F["lean_feetR"][sl] = deg_from_cos(uR[:, 2])
        # feet-based heights relative to the mean ankle origin
        anc = 0.5 * (bp[:, 3] + bp[:, 6])
        hf = np.einsum("nbj,nj->nb", bp - anc[:, None], uF) + ankle_h0
        F["zf_wristL"][sl], F["zf_wristR"][sl] = hf[:, 10], hf[:, 13]
        F["zf_elbowL"][sl], F["zf_elbowR"][sl] = hf[:, 9], hf[:, 12]
        F["zf_pelvis"][sl] = hf[:, 0]
        F["zf_torso"][sl] = np.einsum("nj,nj->n", -anc, uF) + ankle_h0
        # orientation-free distances (torso frame)
        dwk = np.minimum(np.linalg.norm(bp[:, 10] - bp[:, 2], axis=-1), np.linalg.norm(bp[:, 13] - bp[:, 5], axis=-1))
        dek = np.minimum(np.linalg.norm(bp[:, 9] - bp[:, 2], axis=-1), np.linalg.norm(bp[:, 12] - bp[:, 5], axis=-1))
        arm = bp[:, [9, 10, 12, 13]]
        kn = bp[:, [2, 5]]
        dak = np.linalg.norm(arm[:, :, None] - kn[:, None], axis=-1).min(axis=(1, 2))
        F["d_wrist_knee"][sl], F["d_elbow_knee"][sl], F["d_arm_knee"][sl] = dwk, dek, dak
        # reconstruction for in-clip rows
        k = np.flatnonzero(ic)
        frk = fr[k]
        Rr = RT[frk] @ np.swapaxes(E[k], -1, -2)
        F["Rrob"][s0 + k] = Rr
        F["lean_rec"][s0 + k] = deg_from_cos(Rr[:, 2, 2])
        F["lean_rec_signed"][s0 + k] = deg_from_cos(Rr[:, 2, 2]) * np.sign(-Rr[:, 2, 0])
        F["lean_ref"][s0 + k] = lean_ref_f[frk]
        F["tilt_footL"][s0 + k] = deg_from_cos((Rr @ B[k, 3])[:, 2, 2])
        F["tilt_footR"][s0 + k] = deg_from_cos((Rr @ B[k, 6])[:, 2, 2])
        F["pelvis_lean_rec"][s0 + k] = deg_from_cos((Rr @ B[k, 0])[:, 2, 2])
        za = PT[frk, 2] - np.einsum("nj,nj->n", Rr[:, 2], posb[k])
        zb = za[:, None] + np.einsum("nj,nbj->nb", Rr[:, 2], bp[k])
        F["z_torso"][s0 + k] = za
        F["z_pelvis"][s0 + k] = zb[:, 0]
        F["z_wristL"][s0 + k], F["z_wristR"][s0 + k] = zb[:, 10], zb[:, 13]
        F["z_elbowL"][s0 + k], F["z_elbowR"][s0 + k] = zb[:, 9], zb[:, 12]
        F["z_kneeL"][s0 + k], F["z_kneeR"][s0 + k] = zb[:, 2], zb[:, 5]
        pa = PT[frk] - np.einsum("nij,nj->ni", Rr, posb[k])
        F["pp"][s0 + k] = pa + np.einsum("nij,nj->ni", Rr, bp[k, 0])
        # current-state tracking errors as BadTracking computes them (validated vs next_err_* of the previous row)
        Rref = RT[frk]
        M = Rr @ np.swapaxes(Rref, -1, -2)
        yaw = np.arctan2(M[:, 1, 0], M[:, 0, 0])
        cz, sz = np.cos(yaw), np.sin(yaw)
        Rz = np.zeros((len(k), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cz, -sz, sz, cz, 1
        dz = np.einsum("nj,nj->n", Rr[:, 2], posb[k])
        rel = np.einsum("nij,nbj->nbi", Rz, PB[frk] - PT[frk][:, None])
        rel[:, :, 2] += dz[:, None]
        err = np.linalg.norm(rel - np.einsum("nij,nbj->nbi", Rr, bp[k]), axis=-1)
        F["e_pos"][s0 + k] = np.linalg.norm(posb[k], axis=-1)
        F["e_ori"][s0 + k] = np.abs(Rref[:, 2, 2] - Rr[:, 2, 2])
        F["e_ankle"][s0 + k] = err[:, [3, 6]].max(1)
        F["e_wrist"][s0 + k] = err[:, [10, 13]].max(1)
        F["e_bodymax"][s0 + k] = err.max(1)
        F["e_rootori"][s0 + k] = np.arccos(np.clip((np.trace(E[k], axis1=1, axis2=2) - 1) / 2, -1, 1))
        # terminal rows in this chunk: use next obs and the clip at frame + 1
        tsel = np.flatnonzero((term_rows >= s0) & (term_rows < s1))
        if len(tsel):
            rows = term_rows[tsel]
            nc = nco[s0:s1][rows - s0].astype(np.float64)
            f1 = frame[rows] + 1
            ok = (f1 >= 0) & (f1 < T)
            En = six(nc[:, 151:157])
            pbn = nc[:, 157:160]
            Bpn = nc[:, 244:286].reshape(-1, 14, 3)
            TR["pos"][tsel] = np.linalg.norm(pbn, axis=-1)
            TR["pos_sim"][tsel] = col["next_err_root_pos"][rows]
            TR["bodymax_sim"][tsel] = col["next_err_body_pos_max"][rows]
            o = np.flatnonzero(ok)
            if len(o):
                fo = f1[o]
                Rref = RT[fo]
                Rr = Rref @ np.swapaxes(En[o], -1, -2)
                TR["ori"][tsel[o]] = np.abs(Rref[:, 2, 2] - Rr[:, 2, 2])
                TR["lean_rob"][tsel[o]] = deg_from_cos(Rr[:, 2, 2])
                TR["lean_ref"][tsel[o]] = lean_ref_f[fo]
                M = Rr @ np.swapaxes(Rref, -1, -2)
                yaw = np.arctan2(M[:, 1, 0], M[:, 0, 0])
                cz, sz = np.cos(yaw), np.sin(yaw)
                Rz = np.zeros((len(o), 3, 3))
                Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cz, -sz, sz, cz, 1
                dz = np.einsum("nj,nj->n", Rr[:, 2], pbn[o])
                rel = np.einsum("nij,nbj->nbi", Rz, PB[fo] - PT[fo][:, None])
                rel[:, :, 2] += dz[:, None]
                err = np.linalg.norm(rel - np.einsum("nij,nbj->nbi", Rr, Bpn[o]), axis=-1)
                TR["ankle"][tsel[o]] = err[:, [3, 6]].max(1)
                TR["wrist"][tsel[o]] = err[:, [10, 13]].max(1)
                TR["bodymax"][tsel[o]] = err.max(1)
                TR["argmax_body"][tsel[o]] = err.argmax(1)
        print(f"{tag}: {s1}/{N}", flush=True)

    # gyro integration
    lean_gyro = np.full(N, np.nan, np.float32)
    gyro_init = np.full(N, -1, np.int8)  # 0 standing/feet, 1 reset/rec
    gyro_k = np.full(N, -1, np.int32)  # steps since init
    i0 = np.full(len(starts), -1, np.int64)
    mode = np.full(len(starts), -1, np.int8)
    sf = frame[starts]
    lens = ends - starts + 1
    # standing init at frame -1 for episodes that started >= 10 steps before
    a = np.flatnonzero((sf <= -11) & (sf + lens - 1 >= -1))
    i0[a] = starts[a] + (-1 - sf[a])
    mode[a] = 0
    b = np.flatnonzero((sf >= 0) & (sf < T))
    i0[b] = starts[b]
    mode[b] = 1
    sel = np.flatnonzero(i0 >= 0)
    Rp = np.empty((len(sel), 3, 3))
    ia = sel[mode[sel] == 0]
    ib = sel[mode[sel] == 1]
    pos_in_sel = {e: j for j, e in enumerate(sel)}
    ja = np.array([pos_in_sel[e] for e in ia], int)
    jb = np.array([pos_in_sel[e] for e in ib], int)
    if len(ja):
        Rt0 = rot_to_up(F["uF"][i0[ia]].astype(np.float64))
        Rp[ja] = Rt0 @ F["Bp"][i0[ia]].astype(np.float64)
    if len(jb):
        Rp[jb] = F["Rrob"][i0[ib]].astype(np.float64) @ F["Bp"][i0[ib]].astype(np.float64)
    endr = ends[sel]
    cur = i0[sel].copy()
    act = np.ones(len(sel), bool)
    kk = 0
    while act.any():
        j = np.flatnonzero(act)
        r = cur[j]
        Rt = Rp[j] @ np.swapaxes(F["Bp"][r].astype(np.float64), -1, -2)
        lean_gyro[r] = deg_from_cos(Rt[:, 2, 2])
        gyro_init[r] = mode[sel[j]]
        gyro_k[r] = kk
        nxt = r + 1
        go = nxt <= endr[j]
        jg = j[go]
        wbar = 0.5 * (F["w"][r[go]] + F["w"][nxt[go]]).astype(np.float64)
        Rp[jg] = Rp[jg] @ rodrigues(wbar * DT)
        cur[jg] = nxt[go]
        act[j[~go]] = False
        kk += 1

    keep = {k: v for k, v in F.items() if k not in ("Bp", "uF", "w")}
    np.savez(f"{out}/feat_{tag}.npz", frame=frame, gs=col["next_global_step"], eid=eid, ep=ep, kstep=kstep,
             start_frame=start_frame, bad=col["next_done_bad_tracking"], ends=col["next_done_motion_ends"],
             dones=col["dones"], rew=col["rewards"], err_root_pos=col["next_err_root_pos"],
             err_root_ori=col["next_err_root_ori"], err_body_max=col["next_err_body_pos_max"],
             lean_gyro=lean_gyro, gyro_init=gyro_init, gyro_k=gyro_k, jsel=np.array(jsel), dof_names=np.array(names),
             term_rows=term_rows, **{"T_" + k: v for k, v in TR.items()}, **keep,
             thr=np.array([thr_pos, thr_ori, thr_body]), robot=rb, lean_ref_f=lean_ref_f)
    print(f"{tag}: saved", flush=True)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for tag in sys.argv[2:] or list(DS):
        run(tag, out)
