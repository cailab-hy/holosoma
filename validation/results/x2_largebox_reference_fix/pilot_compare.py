#!/usr/bin/env python3
"""Compare largebox FastSAC episode-data collections: baseline X2, pilots, G1.

Stage "h5" (hssim python): per dataset, late 40% of the collection (next_global_step):
  - full runs: episodes that start at motion_time_step 0 and end with next_done_motion_ends; per 100 episodes started at 0
  - motion-end rate over all episodes, mean episode length
  - bad-tracking hazard per 100 steps by segment of the clip (clip frame = motion_time_step - 100)
  - mean step reward by segment
  - a sample of states in the deep holds and rises (up to 40 per frame, episodes started >= 30 frames earlier),
    reconstructed from the critic observation and the dataset's own reference clip (pelvis pose, torso rotation,
    joints) -> STATES npz
Stage "fk" (retargeting python): per sampled state, trunk lean, lowest elbow/wrist/hand geom above the floor, static
  waist-pitch load (training MJCF, contacts off), waist pitch at / beyond the soft limit.

usage (repo root):
  hssim:        python validation/results/x2_largebox_reference_fix/pilot_compare.py h5 OUT_DIR [baseline,cap22,g1like,cap22fc,g1likefc,thighsx,waist48,g1matched,g1matchedhp,g1]
  retargeting:  python validation/results/x2_largebox_reference_fix/pilot_compare.py fk OUT_DIR
"""

import json
import os
import sys

import numpy as np

PREPEND, T = 100, 325
X2_ORIG = "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
DATASETS = {
    "X2 baseline (orig ref)": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5", X2_ORIG),
    "X2 cap22 pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22_dataset.h5",
                       "validation/results/x2_largebox_reference_fix/cap22/sub3_largebox_003_mj.npz"),
    "X2 G1-style pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1like_handw3.0_ori1.05_body0.5_dataset.h5",
                          X2_ORIG),
    "X2 cap22fc pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5",
                         "validation/results/x2_largebox_reference_fix/feetcom/cap22_fixed/sub3_largebox_003_mj.npz"),
    "X2 G1-style fc pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1like_fc_handw3.0_ori1.05_body0.5_dataset.h5",
                             "validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"),
    "X2 thighsx pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5",
                         "validation/results/x2_largebox_reference_fix/thighs/sub3_largebox_003_mj.npz"),
    "X2 waist48 pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5",
                         "validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"),
    "X2 G1-matched pilot": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_dataset.h5",
                            "validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"),
    "X2 G1-matched handpen": ("x2", "offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_handw3.0_dataset.h5",
                              "validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"),
    "G1": ("g1", "offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
           "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"),
}
IDS = {"X2 baseline (orig ref)": "baseline", "X2 cap22 pilot": "cap22", "X2 G1-style pilot": "g1like",
       "X2 cap22fc pilot": "cap22fc", "X2 G1-style fc pilot": "g1likefc",
       "X2 thighsx pilot": "thighsx", "X2 waist48 pilot": "waist48",
       "X2 G1-matched pilot": "g1matched",
       "X2 G1-matched handpen": "g1matchedhp", "G1": "g1"}
SEGS = {"stoop1 descend 0-29": (0, 30), "stoop1 hold 30-59": (30, 60), "stoop1 rise 60-104": (60, 105),
        "carry 105-209": (105, 210), "stoop2 descend 210-254": (210, 255), "stoop2 hold 255-284": (255, 285),
        "stoop2 rise 285-324": (285, 325)}
SAMPLE_FRAMES = list(range(30, 60, 3)) + list(range(60, 105, 3)) + list(range(255, 285, 3)) + list(range(285, 325, 3))
CHUNK = 200_000


def stage_h5(out, only=None):
    import h5py

    from holosoma.config_values import robot

    summary = {}
    for tag, (rb, path, clip) in DATASETS.items():
        if only and IDS[tag] not in only:
            continue
        if not os.path.exists(path):
            print(f"[skip] {tag}: {path} missing")
            continue
        R = robot.g1_29dof if rb == "g1" else robot.x2_ultra_29dof
        names = list(R.dof_names)
        default = np.array([R.init_state.default_joint_angles.get(n, 0.0) for n in names], np.float32)
        with h5py.File(path, "r") as f:
            gs = f["next_global_step"][:]
            ts = f["motion_time_step"][:]
            eid = f["episode_id"][:]
            bad = f["next_done_bad_tracking"][:].astype(bool)
            ends = f["next_done_motion_ends"][:].astype(bool)
            rew = f["rewards"][:]
            late = gs >= np.quantile(gs, 0.6)
            last = np.r_[eid[1:] != eid[:-1], True]
            idx_last = np.flatnonzero(last)
            starts = np.r_[0, idx_last[:-1] + 1]
            ep_late = late[starts]
            st0 = ts[starts] == 0
            full = ends[idx_last]
            start_ts = np.repeat(ts[starts], idx_last - starts + 1)
            frame = ts - PREPEND
            inclip = (frame >= 0) & (frame < T)
            res = dict(episodes_late=int(ep_late.sum()), started_at_0=int((ep_late & st0).sum()),
                       full_runs=int((ep_late & st0 & full).sum()),
                       motion_end_rate=float(full[ep_late].mean() * 100),
                       mean_ep_len=float((idx_last - starts + 1)[ep_late].mean()), segs={})
            for s, (a, b) in SEGS.items():
                m = late & inclip & (frame >= a) & (frame < b)
                res["segs"][s] = dict(hazard=float(100 * (m & bad).sum() / max(m.sum(), 1)), reward=float(rew[m].mean()))
            # sample states: episodes started >= 30 frames before
            rng = np.random.default_rng(0)
            arrived = (start_ts - PREPEND) <= frame - 30
            pick = []
            for fr in SAMPLE_FRAMES:
                c = np.flatnonzero(late & arrived & (frame == fr))
                if len(c):
                    pick.append(rng.choice(c, min(40, len(c)), replace=False))
            pick = np.sort(np.concatenate(pick))
            crit = np.empty((len(pick), 286), np.float32)
            co = f["critic_observations"]
            k = 0
            for s0 in range(0, len(gs), CHUNK):
                s1 = min(s0 + CHUNK, len(gs))
                m = pick[(pick >= s0) & (pick < s1)]
                if len(m):
                    crit[k:k + len(m)] = co[s0:s1][m - s0]
                    k += len(m)
        mo = np.load(clip)
        bn = list(mo["body_names"])
        fr = frame[pick]
        RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")])
        PT = mo["body_pos_w"][:, bn.index("torso_link")]
        E = six(crit[:, 151:157])
        Rrob = RT[fr] @ np.swapaxes(E, -1, -2)
        B = six(crit[:, 160:244].reshape(-1, 14, 6))
        Rp = Rrob @ B[:, 0]
        p_rt = PT[fr] - np.einsum("nij,nj->ni", Rrob, crit[:, 157:160].astype(np.float64))
        p_rp = p_rt + np.einsum("nij,nj->ni", Rrob, crit[:, 244:247].astype(np.float64))
        key = tag.split(" (")[0].replace(" ", "_")
        np.savez(f"{out}/states_{key}.npz", robot=rb, frame=fr, q=crit[:, 35:64] + default, Rp=Rp, pp=p_rp, Rt=Rrob,
                 dof_names=np.array(names))
        res["sampled_states"] = int(len(pick))
        summary[tag] = res
        print(f"{tag}: {json.dumps(res)}", flush=True)
    json.dump(summary, open(f"{out}/h5_summary.json", "w"), indent=1)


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


def stage_fk(out, only=None):
    import mujoco

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compare_g1_reference as C

    summary = json.load(open(f"{out}/h5_summary.json"))
    WIN = {"stoop1 hold 30-59": (30, 60), "stoop1 rise 60-104": (60, 105), "stoop2 hold 255-284": (255, 285),
           "stoop2 rise 285-324": (285, 325)}
    print("\n== outcomes (late 40% of each collection)")
    print(f"{'dataset':26s} {'full runs / started at 0':>26s} {'motion-end %':>12s} {'mean ep len':>11s} | hazard per 100 steps: "
          + " ".join(f"{s.split()[0]}{s.split()[1][:4]}" for s in SEGS))
    for tag, r in summary.items():
        print(f"{tag:26s} {r['full_runs']:>12d} / {r['started_at_0']:<11d} {r['motion_end_rate']:12.1f} {r['mean_ep_len']:11.0f} | "
              + " ".join(f"{r['segs'][s]['hazard']:10.2f}" for s in SEGS))
    print("\n== sampled states (episodes started >= 30 frames earlier): trunk lean p50 / hands within 1 cm of the floor /"
          " static waist load p50 / waist pitch beyond 0.9*limit")
    for tag in summary:
        key = tag.split(" (")[0].replace(" ", "_")
        s = np.load(f"{out}/states_{key}.npz")
        rb = str(s["robot"])
        m, d = C.load(rb)
        B = mujoco.mjtObj.mjOBJ_BODY
        bn = lambda g: mujoco.mj_id2name(m, B, m.geom_bodyid[g])
        col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        arm = [g for g in col if any(k in bn(g) for k in ("elbow", "wrist", "hand"))]
        qa = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in s["dof_names"]])
        wj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
        hi = m.jnt_range[wj][1]
        lean, hand, load, wp = [], [], [], []
        for i in range(len(s["frame"])):
            d.qpos[:] = 0
            d.qpos[:3] = s["pp"][i]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, s["Rp"][i].reshape(-1))
            d.qpos[3:7] = quat
            d.qpos[qa] = s["q"][i]
            d.qvel[:] = 0
            d.qacc[:] = 0
            mujoco.mj_inverse(m, d)
            lean.append(np.degrees(np.arccos(np.clip(s["Rt"][i][2, 2], -1, 1))))
            hand.append(min(C.lowest(m, d, g) for g in arm))
            load.append(abs(d.qfrc_inverse[m.jnt_dofadr[wj]]))
            wp.append(d.qpos[m.jnt_qposadr[wj]])
        lean, hand, load, wp = map(np.array, (lean, hand, load, wp))
        fr = s["frame"]
        line = f"{tag:26s}"
        for w, (a, b) in WIN.items():
            k = (fr >= a) & (fr < b)
            line += (f" | {w.split()[0]} {w.split()[1]}: lean {np.median(lean[k]):3.0f}, hands {100 * np.mean(hand[k] < 0.01):3.0f}%,"
                     f" load {np.median(load[k]):4.1f}, wp>soft {100 * np.mean(wp[k] > 0.9 * hi):3.0f}%")
        print(line)
        print(f"{'':26s}   reward per step: " + " ".join(f"{sg.split()[0]}{sg.split()[1][:4]} {summary[tag]['segs'][sg]['reward']:.3f}" for sg in SEGS))


if __name__ == "__main__":
    stage, out = sys.argv[1], sys.argv[2]
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    {"h5": stage_h5, "fk": stage_fk}[stage](out, only)
