#!/usr/bin/env python3
"""Stage D: G1S trajectories aligned on hold1 termination; last-5% shallow episodes; wrist error in the hold."""
import sys

import numpy as np

fd = sys.argv[1]
HEAD = np.array([0.00835, 0.0, 0.408])
for tag in sys.argv[2:]:
    d = np.load(f"{fd}/feat_{tag}.npz")
    fr, sf, gs, ep, ks = d["frame"], d["start_frame"], d["gs"], d["ep"], d["kstep"]
    u = (gs - gs.min()) / (gs.max() - gs.min())
    lr = d["lean_rec"]
    jsel = list(d["jsel"])
    q = np.degrees(d["q"])
    wp = q[:, jsel.index("waist_pitch_joint")]
    hp = 0.5 * (q[:, jsel.index("left_hip_pitch_joint")] + q[:, jsel.index("right_hip_pitch_joint")])
    kn = 0.5 * (q[:, jsel.index("left_knee_joint")] + q[:, jsel.index("right_knee_joint")])
    an = 0.5 * (q[:, jsel.index("left_ankle_pitch_joint")] + q[:, jsel.index("right_ankle_pitch_joint")])
    zw = np.minimum(d["z_wristL"], d["z_wristR"])
    zh = d["z_torso"] + np.einsum("nj,j->n", d["Rrob"][:, 2], HEAD)
    ew = d["e_wrist"]
    last = np.r_[ep[1:] != ep[:-1], True]
    bad = d["bad"].astype(bool)
    ends_bad_hold1 = np.flatnonzero(last & bad & (fr + 1 >= 30) & (fr + 1 < 60) & (sf <= 0))
    for nm, sel in (("late 40% (u>=0.6)", u[ends_bad_hold1] >= 0.6), ("last 5% (u>=0.95)", u[ends_bad_hold1] >= 0.95)):
        e = ends_bad_hold1[sel]
        print(f"\n[{tag}] episodes through the descent that terminated (bad tracking) in hold1, {nm}: {len(e)}; aligned on the terminal row")
        print(f"{'k':>4s} {'frame':>5s} | {'lean':>5s} {'p10':>4s} {'p90':>4s} | {'waistP':>6s} {'hipP':>5s} {'knee':>5s} {'ankP':>5s} | {'wrist z':>7s} {'head z':>6s} | {'wrist err':>9s}")
        for k in (-30, -20, -15, -10, -6, -3, -1, 0):
            r = e + k
            ok = (r >= 0) & (ep[np.clip(r, 0, None)] == ep[e])
            r = r[ok]
            if len(r) < 5:
                continue
            print(f"{k:4d} {np.median(fr[r]):5.0f} | {np.median(lr[r]):5.0f} {np.percentile(lr[r],10):4.0f} {np.percentile(lr[r],90):4.0f} |"
                  f" {np.median(wp[r]):6.1f} {np.median(hp[r]):5.0f} {np.median(kn[r]):5.0f} {np.median(an[r]):5.0f} |"
                  f" {100*np.median(zw[r]):7.1f} {100*np.median(zh[r]):6.1f} | {np.median(ew[r]):9.2f}")
    # wrist error and lean during hold1 rows in the last 5%: shallow vs deep
    m = (u >= 0.95) & (fr >= 30) & (fr < 60) & (sf <= fr - 30)
    for nm, mm in (("lean 30-55", m & (lr >= 30) & (lr <= 55)), ("lean 55-100", m & (lr > 55) & (lr <= 100)), ("lean > 100", m & (lr > 100))):
        if mm.sum() < 5:
            continue
        print(f"[{tag} last 5% hold1 rows {nm}] n {mm.sum()}: waistP {np.median(wp[mm]):.1f} hipP {np.median(hp[mm]):.0f} knee {np.median(kn[mm]):.0f} ankP {np.median(an[mm]):.0f}"
              f" wrist z {100*np.median(zw[mm]):.0f} head z {100*np.median(zh[mm]):.0f} pelvis z {100*np.median(d['z_pelvis'][mm]):.0f} wrist err {np.median(ew[mm]):.2f}"
              f" (p90 {np.percentile(ew[mm],90):.2f}) ankle err {np.median(d['e_ankle'][mm]):.2f} anchor err {np.median(d['e_pos'][mm]):.2f} ori diff {np.median(d['e_ori'][mm]):.2f}")
    # shallow episodes in the last 5%: do they survive?
    nep = ep.max() + 1
    e_sf = np.full(nep, 10**6); e_sf[ep[ks == 0]] = fr[ks == 0]
    e_lf = np.full(nep, -10**6); e_lf[ep[last]] = fr[last]
    e_bad = np.zeros(nep, bool); e_bad[ep[last]] = bad[last]
    sh = m & (lr >= 30) & (lr <= 55) & (zw > 0.15)
    cnt = np.bincount(ep[sh], minlength=nep)
    E = np.flatnonzero(cnt >= 10)
    if len(E):
        print(f"[{tag} last 5%] episodes with >= 10 shallow hold1 frames: {len(E)}; last frame p10/50/90 {np.percentile(e_lf[E], [10, 50, 90])};"
              f" reached hold1 end {100*np.mean(e_lf[E]>=59):.0f}%, rise1 end {100*np.mean(e_lf[E]>=104):.0f}%, hold2 end {100*np.mean(e_lf[E]>=284):.0f}%, motion end {100*np.mean(e_lf[E]>=324):.0f}%")
        rows = np.flatnonzero(np.isin(ep, E) & (fr >= 230) & (fr < 300))
        if len(rows):
            for a, b in ((245, 255), (255, 270), (270, 285), (285, 300)):
                mm = (fr[rows] >= a) & (fr[rows] < b)
                if mm.sum():
                    rr = rows[mm]
                    print(f"     same episodes, frames {a}-{b}: n {len(rr)} lean p50 {np.median(lr[rr]):.0f} wrist z {100*np.median(zw[rr]):.0f}")
    # hold2 rows in the last 5%
    m2 = (u >= 0.95) & (fr >= 255) & (fr < 285) & (sf <= fr - 30)
    print(f"[{tag} last 5% hold2] n {m2.sum()}: lean p50 {np.median(lr[m2]) if m2.sum() else np.nan:.0f}, %lean<55 {100*np.mean(lr[m2]<55) if m2.sum() else np.nan:.0f}")
