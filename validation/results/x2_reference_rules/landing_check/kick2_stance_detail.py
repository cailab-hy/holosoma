#!/usr/bin/env python3
"""kick2, second kick: what the stance (left) foot and the pelvis do while the kicking (right) foot is in the air.

Per rollout (complete envs), over clip frames F0..F1 (default 204..250, single support in every kick2 reference):
  * per frame: share of envs with the stance foot unloaded (< 20 N), and with both feet unloaded (flight)
  * per env: longest unloaded stretch of the stance foot, how far its contact point gets from where it is at F0 (largest
    distance inside the window, and the path length), how far it turns (yaw range inside the window), horizontal
    travel of the pelvis between F0 and F1
and the same displacement, turn and pelvis travel in the reference clip.
  * per frame (median over the envs): distance of the stance contact point from where it is at F0.
World-frame differences from the reference are not listed: by the second kick every kick2 teacher has drifted about
20 cm from the reference in the world frame, so they say nothing about the kick (compare relative to the stance foot).

usage: python kick2_stance_detail.py ROLLOUT.npz [ROLLOUT.npz ...] [--frames F0 F1]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import PRE, SOLE, THR, qmat, resolve  # noqa: E402


def yaw(quat):
    R = qmat(np.asarray(quat, dtype=np.float64))
    return np.degrees(np.arctan2(R[..., 1, 0], R[..., 0, 0]))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def contact_xy(pos, quat):
    return (np.asarray(pos, dtype=np.float64) + np.einsum("...ij,j->...i", qmat(np.asarray(quat, dtype=np.float64)), SOLE[-1]))[..., :2]


def main(path, f0, f1):
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    kb = [str(b) for b in d["kin_bodies"]]; fb = [str(b) for b in d["foot_bodies"]]
    r = np.load(resolve(str(d["motion_file"])), allow_pickle=True)
    bn = [str(b) for b in r["body_names"]]
    il, ip = bn.index("left_ankle_roll_link"), bn.index("pelvis")
    rxy = contact_xy(r["body_pos_w"][:, il], r["body_quat_w"][:, il]); ryaw = yaw(r["body_quat_w"][:, il])
    ref_move = 100 * np.linalg.norm(rxy[f0:f1 + 1] - rxy[f0], axis=1).max()
    ry = np.degrees(np.unwrap(np.radians(ryaw[f0:f1 + 1]))); ref_turn = ry.max() - ry.min()
    ref_path = 100 * np.linalg.norm(np.diff(rxy[f0:f1 + 1], axis=0), axis=1).sum()
    ref_pel = 100 * np.linalg.norm(r["body_pos_w"][f1, ip, :2] - r["body_pos_w"][f0, ip, :2])

    step, dones = d["step"], d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)
    ok = np.flatnonzero(dones.any(0) & (step[t_done, np.arange(E)] >= int(d["motion_steps"]) - 3))
    kin0 = d["kin"][:, 0]
    fn = np.linalg.norm(d["fxyz"], axis=-1).max(1)
    load_l = fn[:, :, fb.index("left_ankle_roll_link")] > THR
    load_r = fn[:, :, fb.index("right_ankle_roll_link")] > THR
    lk = kin0[:, :, kb.index("left_ankle_roll_link")]
    xy = contact_xy(lk[..., 0:3], lk[..., 3:7]); yw = yaw(lk[..., 3:7])
    pel = kin0[:, :, kb.index("pelvis"), 0:2].astype(np.float64)

    frames = np.arange(f0, f1 + 1)
    un = np.full((len(ok), len(frames)), np.nan); fl = np.full_like(un, np.nan)
    move, turn, path_len, ptrav, longest = [], [], [], [], []
    for i, e in enumerate(ok):
        idx = []
        for j, f in enumerate(frames):
            t = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f)
            if not len(t):
                idx.append(-1); continue
            t = int(t[-1]); idx.append(t)
            un[i, j] = not load_l[t, e]; fl[i, j] = (not load_l[t, e]) and (not load_r[t, e])
        idx = np.array(idx)
        if (idx < 0).any():
            continue
        move.append(100 * np.linalg.norm(xy[idx, e] - xy[idx[0], e], axis=1).max())
        y = np.degrees(np.unwrap(np.radians(yw[idx, e]))); turn.append(y.max() - y.min())
        path_len.append(100 * np.linalg.norm(np.diff(xy[idx, e], axis=0), axis=1).sum())
        ptrav.append(100 * np.linalg.norm(pel[idx[-1], e] - pel[idx[0], e]))
        run, best = 0, 0
        for u in un[i]:
            run = run + 1 if u else 0; best = max(best, run)
        longest.append(best * 0.02)
    q = lambda v, p: float(np.quantile(v, p))  # noqa: E731
    print(f"\n=== {path}\n complete envs {len(ok)} / {E}, clip frames {f0}..{f1}")
    print(f" stance foot moved   policy {np.median(move):5.1f} cm (p10~p90 {q(move, .1):.1f}~{q(move, .9):.1f}) | reference {ref_move:.1f} cm")
    print(f" stance foot path    policy {np.median(path_len):5.1f} cm (p10~p90 {q(path_len, .1):.1f}~{q(path_len, .9):.1f}) | reference {ref_path:.1f} cm")
    print(f" stance foot turned  policy {np.median(turn):5.1f} deg (p10~p90 {q(turn, .1):.1f}~{q(turn, .9):.1f}) | reference {ref_turn:.1f} deg")
    print(f" pelvis travel       policy {np.median(ptrav):5.1f} cm (p10~p90 {q(ptrav, .1):.1f}~{q(ptrav, .9):.1f}) | reference {ref_pel:.1f} cm")
    print(f" longest stance-foot unloading: median {np.median(longest):.2f} s, p90 {q(longest, .9):.2f} s; envs with any unloading >= 0.04 s: {100 * np.mean(np.array(longest) >= 0.04):.0f} %")
    print(f" envs with any flight frame (both feet < {THR:.0f} N): {100 * np.mean(np.nanmax(fl, axis=1) > 0):.0f} %")
    print("   frame | stance foot unloaded % | both feet unloaded % | stance point from its F0 place cm")
    for j in range(0, len(frames), 2):
        f = frames[j]; sd = []
        for e in ok:
            t = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f)
            t0 = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f0)
            if len(t) and len(t0):
                sd.append(np.linalg.norm(xy[int(t[-1]), e] - xy[int(t0[-1]), e]))
        print(f"   {f:5d} | {100 * np.nanmean(un[:, j]):3.0f} | {100 * np.nanmean(fl[:, j]):3.0f} | {100 * np.median(sd):5.1f}")

if __name__ == "__main__":
    args = sys.argv[1:]
    f0, f1 = 204, 250
    if "--frames" in args:
        k = args.index("--frames"); f0, f1 = int(args[k + 1]), int(args[k + 2]); args = args[:k] + args[k + 3:]
    for p in args:
        main(p, f0, f1)
