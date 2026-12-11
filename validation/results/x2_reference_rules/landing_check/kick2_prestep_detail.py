#!/usr/bin/env python3
"""kick2, the step before the second kick: does the policy take the reference's step with the left foot, and where do
its feet stand when the kick starts?

Per rollout (complete envs), clip frames F0..F1 (default 166..206), policy against its own reference clip:
  * per frame: share of envs with the left / right foot unloaded (< 20 N), median height of the lowest left sole point,
    median horizontal speed of the left and the right contact point (the reference's values beside them)
  * per env: the left foot's longest unloaded stretch in the window (seconds, first and last frame), its largest sole
    height in it, how far the left contact point goes between frames A and B (--ab, default 176 and 203), how far the
    right contact point moves over the floor between them (path length while loaded)
  * at frame B (the kick starts): the left contact point relative to the right one, in the right foot's heading frame
    (forward, left) - policy, reference, and the policy's offset from the reference.

usage: python kick2_prestep_detail.py ROLLOUT.npz [ROLLOUT.npz ...] [--frames F0 F1] [--ab A B]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import PRE, SOLE, THR, qmat, resolve  # noqa: E402


def sole(pos, quat):
    """lowest sole point height, contact point xy, heading (rad)"""
    R = qmat(np.asarray(quat, dtype=np.float64))
    p = np.asarray(pos, dtype=np.float64)
    pts = p[..., None, :] + np.einsum("...ij,kj->...ki", R, SOLE)
    return pts[..., 2].min(-1), pts[..., -1, :2], np.arctan2(R[..., 1, 0], R[..., 0, 0])


def rel(l_xy, r_xy, r_yaw):
    """left contact point from the right one in the right foot's heading frame: (forward, left) cm"""
    d = l_xy - r_xy
    c, s = np.cos(r_yaw), np.sin(r_yaw)
    return 100 * np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def main(path, f0, f1, fa, fb_):
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    kb = [str(b) for b in d["kin_bodies"]]; fbod = [str(b) for b in d["foot_bodies"]]
    r = np.load(resolve(str(d["motion_file"])), allow_pickle=True)
    bn = [str(b) for b in r["body_names"]]
    ref = {s: sole(r["body_pos_w"][:, bn.index(f"{s}_ankle_roll_link")], r["body_quat_w"][:, bn.index(f"{s}_ankle_roll_link")]) for s in ("left", "right")}
    rspd = {s: np.linalg.norm(np.gradient(ref[s][1], 0.02, axis=0), axis=1) for s in ref}

    step, dones = d["step"], d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)
    ok = np.flatnonzero(dones.any(0) & (step[t_done, np.arange(E)] >= int(d["motion_steps"]) - 3))
    kin0 = d["kin"][:, 0]
    fn = np.linalg.norm(d["fxyz"], axis=-1).max(1)
    load = {s: fn[:, :, fbod.index(f"{s}_ankle_roll_link")] > THR for s in ("left", "right")}
    pol = {s: sole(kin0[:, :, kb.index(f"{s}_ankle_roll_link"), 0:3], kin0[:, :, kb.index(f"{s}_ankle_roll_link"), 3:7]) for s in ("left", "right")}

    frames = np.arange(f0, f1 + 1)
    n = len(frames)
    un = {s: np.full((len(ok), n), np.nan) for s in pol}
    low = np.full((len(ok), n), np.nan)
    spd = {s: np.full((len(ok), n), np.nan) for s in pol}
    per = {k: [] for k in ("air_s", "air_from", "air_to", "air_high", "left_go", "right_path", "rel_b", "rel_a")}
    for i, e in enumerate(ok):
        idx = np.full(n, -1)
        for j, f in enumerate(frames):
            t = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f)
            if len(t):
                idx[j] = int(t[-1])
        if (idx < 0).any():
            continue
        for s in pol:
            un[s][i] = ~load[s][idx, e]
            xy = pol[s][1][idx, e]
            spd[s][i] = np.linalg.norm(np.gradient(xy, 0.02, axis=0), axis=1)
        low[i] = pol["left"][0][idx, e]
        best, run, start, span = 0, 0, 0, (0, 0)
        for j in range(n):
            if un["left"][i, j]:
                if run == 0:
                    start = j
                run += 1
                if run > best:
                    best, span = run, (start, j)
            else:
                run = 0
        per["air_s"].append(0.02 * best)
        per["air_from"].append(frames[span[0]] if best else np.nan); per["air_to"].append(frames[span[1]] if best else np.nan)
        per["air_high"].append(100 * low[i, span[0]:span[1] + 1].max() if best else 0.0)
        ja, jb = fa - f0, fb_ - f0
        per["left_go"].append(100 * np.linalg.norm(pol["left"][1][idx[jb], e] - pol["left"][1][idx[ja], e]))
        rxy = pol["right"][1][idx[ja:jb + 1], e]
        moved = np.linalg.norm(np.diff(rxy, axis=0), axis=1)
        per["right_path"].append(100 * moved[load["right"][idx[ja:jb], e]].sum())
        for key, j in (("rel_a", ja), ("rel_b", jb)):
            per[key].append(rel(pol["left"][1][idx[j], e], pol["right"][1][idx[j], e], pol["right"][2][idx[j], e]))
    q = lambda v, p: float(np.nanquantile(v, p))  # noqa: E731
    med = lambda v: float(np.nanmedian(v))  # noqa: E731
    ref_air = [f for f in frames if ref["left"][0][f] > 0.005]
    ref_right_path = 100 * np.linalg.norm(np.diff(ref["right"][1][fa:fb_ + 1], axis=0), axis=1)[ref["right"][0][fa:fb_] < 0.005].sum()
    ra, rb = (rel(ref["left"][1][f], ref["right"][1][f], ref["right"][2][f]) for f in (fa, fb_))
    pa, pb = np.array(per["rel_a"]), np.array(per["rel_b"])
    print(f"\n=== {path}\n reference {resolve(str(d['motion_file']))}\n complete envs {len(ok)} / {E}, clip frames {f0}..{f1}")
    print(f" left foot unloaded, longest stretch   policy {med(per['air_s']):.2f} s (p10~p90 {q(per['air_s'], .1):.2f}~{q(per['air_s'], .9):.2f}), frames {med(per['air_from']):.0f}~{med(per['air_to']):.0f}; "
          f"envs with >= 0.10 s: {100 * np.mean(np.array(per['air_s']) >= 0.10):.0f} % | reference sole above 5 mm: "
          f"{'frames %d~%d (%.2f s)' % (ref_air[0], ref_air[-1], 0.02 * len(ref_air)) if ref_air else 'never'}")
    print(f" left sole height in that stretch      policy {med(per['air_high']):.1f} cm (p10~p90 {q(per['air_high'], .1):.1f}~{q(per['air_high'], .9):.1f}) | reference {100 * ref['left'][0][f0:f1 + 1].max():.1f} cm")
    print(f" left contact point, frame {fa} -> {fb_}     policy {med(per['left_go']):.1f} cm (p10~p90 {q(per['left_go'], .1):.1f}~{q(per['left_go'], .9):.1f}) | reference "
          f"{100 * np.linalg.norm(ref['left'][1][fb_] - ref['left'][1][fa]):.1f} cm")
    print(f" right contact point path while loaded policy {med(per['right_path']):.1f} cm (p10~p90 {q(per['right_path'], .1):.1f}~{q(per['right_path'], .9):.1f}) | reference {ref_right_path:.1f} cm")
    for tag, f, p, rr in (("A", fa, pa, ra), ("B", fb_, pb, rb)):
        m = np.median(p, axis=0)
        off = np.median(p - rr, axis=0)
        print(f" frame {f} ({tag}): left foot from the right foot (forward, left) cm   policy ({m[0]:+.1f}, {m[1]:+.1f}) | reference ({rr[0]:+.1f}, {rr[1]:+.1f}) | "
              f"policy - reference ({off[0]:+.1f}, {off[1]:+.1f}), distance median {np.median(np.linalg.norm(p - rr, axis=1)):.1f} cm (p90 {np.quantile(np.linalg.norm(p - rr, axis=1), .9):.1f})")
    print("   frame | left unloaded % | right unloaded % | left sole height cm policy / ref | left point speed m/s policy / ref | right point speed m/s policy / ref")
    for j in range(0, n, 2):
        f = frames[j]
        print(f"   {f:5d} | {100 * np.nanmean(un['left'][:, j]):3.0f} | {100 * np.nanmean(un['right'][:, j]):3.0f} | {100 * np.nanmedian(low[:, j]):4.1f} / {100 * ref['left'][0][f]:4.1f} | "
              f"{np.nanmedian(spd['left'][:, j]):.2f} / {rspd['left'][f]:.2f} | {np.nanmedian(spd['right'][:, j]):.2f} / {rspd['right'][f]:.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    f0, f1, fa, fb_ = 166, 206, 176, 203
    for flag in ("--frames", "--ab"):
        if flag in args:
            k = args.index(flag)
            if flag == "--frames":
                f0, f1 = int(args[k + 1]), int(args[k + 2])
            else:
                fa, fb_ = int(args[k + 1]), int(args[k + 2])
            args = args[:k] + args[k + 3:]
    for p in args:
        main(p, f0, f1, fa, fb_)
