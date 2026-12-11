#!/usr/bin/env python3
"""kick2, second kick: where the pelvis is over the stance (left) foot, policy against its own reference clip.

Per rollout (complete envs) and clip frame: the pelvis origin relative to the stance foot's contact point (the sole
point under the ankle), in the stance foot's heading frame: forward and left, cm. The kicking (right) foot is on the
right, so a more negative "left" value is the pelvis further toward the kick side. Also the rate of that lateral
distance (m/s, central difference over +-2 frames), and where the kicking foot's contact point is in the same frame.
Median over the envs; the reference's values beside them. Relative to the stance foot, so the world-frame drift of
a teacher does not enter.

usage: python kick2_pelvis_detail.py ROLLOUT.npz [ROLLOUT.npz ...] [--frames F0 F1] [--every N]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import PRE, SOLE, qmat, resolve  # noqa: E402


def contact(pos, quat):
    """contact point xy, heading (rad)"""
    R = qmat(np.asarray(quat, dtype=np.float64))
    return (np.asarray(pos, dtype=np.float64) + np.einsum("...ij,j->...i", R, SOLE[-1]))[..., :2], np.arctan2(R[..., 1, 0], R[..., 0, 0])


def to_frame(d, yaw):
    """world xy difference -> (forward, left) cm in a heading frame"""
    c, s = np.cos(yaw), np.sin(yaw)
    return 100 * np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def main(path, f0, f1, every):
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    kb = [str(b) for b in d["kin_bodies"]]
    r = np.load(resolve(str(d["motion_file"])), allow_pickle=True)
    bn = [str(b) for b in r["body_names"]]
    il, ir, ip = (bn.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link", "pelvis"))
    rl, rlyaw = contact(r["body_pos_w"][:, il], r["body_quat_w"][:, il])
    rr, _ = contact(r["body_pos_w"][:, ir], r["body_quat_w"][:, ir])
    ref_pel = to_frame(r["body_pos_w"][:, ip, :2].astype(np.float64) - rl, rlyaw)
    ref_kick = to_frame(rr - rl, rlyaw)

    step, dones = d["step"], d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)
    ok = np.flatnonzero(dones.any(0) & (step[t_done, np.arange(E)] >= int(d["motion_steps"]) - 3))
    kin0 = d["kin"][:, 0]
    lk, rk, pk = (kin0[:, :, kb.index(n)] for n in ("left_ankle_roll_link", "right_ankle_roll_link", "pelvis"))

    frames = np.arange(f0 - 2, f1 + 3)
    pel = np.full((len(ok), len(frames), 2), np.nan)
    kick = np.full_like(pel, np.nan)
    for i, e in enumerate(ok):
        for j, f in enumerate(frames):
            t = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f)
            if not len(t):
                continue
            t = int(t[-1])
            lxy, lyaw = contact(lk[t, e, 0:3], lk[t, e, 3:7])
            pel[i, j] = to_frame(pk[t, e, 0:2].astype(np.float64) - lxy, lyaw)
            kick[i, j] = to_frame(contact(rk[t, e, 0:3], rk[t, e, 3:7])[0] - lxy, lyaw)
    print(f"\n=== {path}\n reference {resolve(str(d['motion_file']))}\n complete envs {len(ok)} / {E}")
    print("   frame | pelvis from the stance foot (forward, left) cm policy / ref | left, p10~p90 | lateral rate m/s policy / ref | kicking foot (forward, left) cm policy / ref")
    for j in range(2, len(frames) - 2, every):
        f = frames[j]
        m, k = np.nanmedian(pel[:, j], axis=0), np.nanmedian(kick[:, j], axis=0)
        rate = np.nanmedian((pel[:, j + 2, 1] - pel[:, j - 2, 1]) / (4 * 0.02)) / 100
        rrate = (ref_pel[f + 2, 1] - ref_pel[f - 2, 1]) / (4 * 0.02) / 100
        print(f"   {f:5d} | ({m[0]:+5.1f}, {m[1]:+5.1f}) / ({ref_pel[f, 0]:+5.1f}, {ref_pel[f, 1]:+5.1f}) | {np.nanquantile(pel[:, j, 1], .1):+5.1f}~{np.nanquantile(pel[:, j, 1], .9):+5.1f} | "
              f"{rate:+.2f} / {rrate:+.2f} | ({k[0]:+5.1f}, {k[1]:+5.1f}) / ({ref_kick[f, 0]:+5.1f}, {ref_kick[f, 1]:+5.1f})")


if __name__ == "__main__":
    args = sys.argv[1:]
    f0, f1, every = 196, 252, 4
    for flag, n in (("--frames", 2), ("--every", 1)):
        if flag in args:
            k = args.index(flag)
            if flag == "--frames":
                f0, f1 = int(args[k + 1]), int(args[k + 2])
            else:
                every = int(args[k + 1])
            args = args[:k] + args[k + 1 + n:]
    for p in args:
        main(p, f0, f1, every)
