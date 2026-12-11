#!/usr/bin/env python3
"""largebox: trunk lean, waist pitch load and stop, hands, in the stoop holds of a rollout (first episode of every env).

usage: python largebox_detail.py ROLLOUT.npz [...]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import PRE, qmat  # noqa: E402

SEG = {"stoop 1 hold 30-59": (30, 60), "stoop 1 rise 60-104": (60, 105), "carry 105-209": (105, 210),
       "stoop 2 hold 255-284": (255, 285), "stoop 2 rise 285-324": (285, 325)}
for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    dn = [str(j) for j in d["dof_names"]]; kb = [str(b) for b in d["kin_bodies"]]; bn = [str(b) for b in d["body_names"]]
    w = dn.index("waist_pitch_joint")
    hi, lo = float(d["dof_pos_upper"][w]), float(d["dof_pos_lower"][w])
    step, dones = d["step"], d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)
    first = np.arange(T)[:, None] <= t_done[None]
    frame = step - PRE
    lean = np.degrees(np.arccos(np.clip(qmat(d["kin"][:, 0, :, kb.index("torso_link"), 3:7].astype(float))[..., 2, 2], -1, 1)))
    q, qd = d["q"][:, :, w], d["qd"][:, :, w]
    tau = d["tau"][:, :, :, w]; tau_pd = d["tau_pd"][:, :, :, w]  # (T, 4, E)
    tgt = d["target"][:, :, w]
    hands = [i for i, n in enumerate(bn) if "wrist_roll" in n or "hand" in n]
    hz = d["body_pos"][:, :, hands, 2].min(-1)
    print(f"\n=== {path}\n waist pitch limits {lo:.3f} .. {hi:.3f} rad, effort {float(d['effort_limit'][w]):.0f} Nm, kp {float(d['p_gains'][w]):.0f}; hand bodies {[bn[i] for i in hands]}")
    print(" segment | trunk lean p50 (p10~p90) deg | waist torque applied |p50| / p95 Nm | PD demand p95 / max Nm | waist pitch p50 rad | time within 0.01 rad of the stop | PD target p50 / max rad | lowest hand link p10 / min cm")
    for name, (a, b) in SEG.items():
        m = first & (frame >= a) & (frame < b)
        m4 = np.repeat(m[:, None], K, 1)
        ta, tp = np.abs(tau.transpose(0, 1, 2))[m4], np.abs(tau_pd)[m4]
        print(f" {name:22s} | {np.median(lean[m]):3.0f} ({np.quantile(lean[m], 0.1):.0f}~{np.quantile(lean[m], 0.9):.0f}) | {np.median(ta):4.1f} / {np.quantile(ta, 0.95):4.1f} | "
              f"{np.quantile(tp, 0.95):4.1f} / {tp.max():5.1f} | {np.median(q[m]):.3f} | {100 * np.mean(q[m] > hi - 0.01):3.0f} % | {np.median(tgt[m]):.3f} / {tgt[m].max():.3f} | "
              f"{100 * np.quantile(hz[m], 0.1):4.1f} / {100 * hz[m].min():4.1f}")
    # arrivals at the upper stop: speed of the joint in the control step before it first gets within 0.005 rad
    sp = []
    for e in range(E):
        near = (q[: t_done[e] + 1, e] > hi - 0.005) & (frame[: t_done[e] + 1, e] >= 0)
        arr = np.flatnonzero(near[1:] & ~near[:-1]) + 1
        sp += [float(qd[max(t - 1, 0), e]) for t in arr]
    sp = np.array(sp)
    if len(sp):
        print(f" arrivals at the upper stop (within 0.005 rad): {len(sp)} in {E} envs; joint speed just before: p50 {np.median(sp):.2f}, p90 {np.quantile(sp, 0.9):.2f}, max {sp.max():.2f} rad/s")
    over = (q > hi) & first & (frame >= 0)
    print(f" beyond the upper limit: {100 * over.mean():.1f} % of the clip, deepest {np.degrees((q - hi)[over].max()) if over.any() else 0:.1f} deg past it")
