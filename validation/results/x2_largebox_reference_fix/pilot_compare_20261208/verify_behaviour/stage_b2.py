#!/usr/bin/env python3
"""Stage B2: per-frame robot vs reference trajectories, G1S evolution in fine bins, shallow-posture episodes."""
import sys

import numpy as np

sys.path.insert(0, "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/behaviour")
from stage_a import BODIES, DS, REPO, qmat  # noqa: E402

FRAMES = [0, 10, 20, 25, 30, 33, 36, 40, 45, 50, 55, 59, 65, 75, 85, 95, 104, 150, 230, 245, 255, 260, 265, 270, 277, 284, 295, 305, 315, 324]
HEAD = {"x2": np.array([0.00835, 0.0, 0.408]), "g1": np.array([0.01, 0.0, 0.415])}
fd = sys.argv[1]
for tag in sys.argv[2:]:
    rb, path, clip, thr = DS[tag]
    mo = np.load(f"{REPO}/{clip}")
    bn = list(mo["body_names"])
    RT = qmat(mo["body_quat_w"][:, bn.index("torso_link")].astype(np.float64))
    PB = mo["body_pos_w"]
    zpel_ref = PB[:, bn.index("pelvis"), 2]
    zw_ref = np.minimum(PB[:, bn.index(BODIES[rb][10]), 2], PB[:, bn.index(BODIES[rb][13]), 2])
    zhead_ref = PB[:, bn.index("torso_link"), 2] + RT[:, 2] @ HEAD[rb]
    jn = list(mo["joint_names"])
    jp = mo["joint_pos"][:, 7:]
    d = np.load(f"{fd}/feat_{tag}.npz")
    fr, sf, gs = d["frame"], d["start_frame"], d["gs"]
    late = gs >= np.quantile(gs, 0.6)
    lr = d["lean_rec"]
    jsel = list(d["jsel"])
    q = d["q"]
    wp = np.degrees(q[:, jsel.index("waist_pitch_joint")])
    kn = np.degrees(0.5 * (q[:, jsel.index("left_knee_joint")] + q[:, jsel.index("right_knee_joint")]))
    hp = np.degrees(0.5 * (q[:, jsel.index("left_hip_pitch_joint")] + q[:, jsel.index("right_hip_pitch_joint")]))
    zw = np.minimum(d["z_wristL"], d["z_wristR"])
    zp = d["z_pelvis"]
    Rr = d["Rrob"]
    zh = d["z_torso"] + np.einsum("nj,j->n", Rr[:, 2], HEAD[rb])
    ref_kn = np.degrees(0.5 * (jp[:, jn.index("left_knee_joint")] + jp[:, jn.index("right_knee_joint")]))
    ref_hp = np.degrees(0.5 * (jp[:, jn.index("left_hip_pitch_joint")] + jp[:, jn.index("right_hip_pitch_joint")]))
    ref_wp = np.degrees(jp[:, jn.index("waist_pitch_joint")])
    lean_ref = np.degrees(np.arccos(np.clip(RT[:, 2, 2], -1, 1)))
    print(f"\n######## {tag}: per-frame medians, late 40%, episodes that started <= frame-30 (robot | reference)")
    print(f"{'frame':>5s} {'n':>6s} | {'lean':>11s} | {'p10-p90':>9s} | {'waistP':>11s} | {'hipP':>11s} | {'knee':>11s} | {'pelvis z':>11s} | {'wrist z':>11s} | {'head z':>11s}")
    for t in FRAMES:
        m = late & (fr == t) & (sf <= t - 30)
        n = m.sum()
        if n < 5:
            print(f"{t:5d} {n:6d}")
            continue
        md = lambda x: np.median(x[m])
        print(f"{t:5d} {n:6d} | {md(lr):4.0f} | {lean_ref[t]:4.0f} | {np.percentile(lr[m],10):3.0f}-{np.percentile(lr[m],90):3.0f} |"
              f" {md(wp):4.1f} | {ref_wp[t]:4.1f} | {md(hp):4.0f} | {ref_hp[t]:4.0f} | {md(kn):4.0f} | {ref_kn[t]:4.0f} |"
              f" {100*md(zp):4.0f} | {100*zpel_ref[t]:4.0f} | {100*md(zw):4.0f} | {100*zw_ref[t]:4.0f} | {100*md(zh):4.0f} | {100*zhead_ref[t]:4.0f}")
    if tag in ("G1S", "G1", "BASE"):
        # fine evolution over the late part of the collection
        u = (gs - gs.min()) / (gs.max() - gs.min())
        print(f"[{tag} evolution, 5% bins] hold1 rows (started <= frame-30): lean p50 / %lean<55 / %lean>110 / n; episodes through descent: % alive at hold1+10 / +20")
        ep, ks = d["ep"], d["kstep"]
        last = np.r_[ep[1:] != ep[:-1], True]
        nep = ep.max() + 1
        e_sf = np.full(nep, 10**6); e_sf[ep[ks == 0]] = fr[ks == 0]
        e_lf = np.full(nep, -10**6); e_lf[ep[last]] = fr[last]
        e_u = np.zeros(nep); e_u[ep[ks == 0]] = u[ks == 0]
        for b0 in np.arange(0.4, 1.0, 0.05):
            m = (u >= b0) & (u < b0 + 0.05) & (fr >= 30) & (fr < 60) & (sf <= fr - 30)
            e = (e_u >= b0) & (e_u < b0 + 0.05) & (e_sf <= 0) & (e_lf >= 30)
            if m.sum() == 0:
                continue
            print(f"   u {b0:.2f}-{b0+0.05:.2f}: {np.median(lr[m]):4.0f} / {100*np.mean(lr[m]<55):4.1f}% / {100*np.mean(lr[m]>110):4.1f}% / {m.sum():6d};"
                  f" through descent {e.sum():4d}: +10 {100*np.mean(e_lf[e]>=40):4.0f}% +20 {100*np.mean(e_lf[e]>=50):4.0f}% hold-end {100*np.mean(e_lf[e]>=59):4.0f}%")
        # shallow-posture episodes in hold1
        m = late & (fr >= 30) & (fr < 60)
        sh = m & (lr >= 30) & (lr <= 55) & (zw > 0.15)
        cnt = np.bincount(ep[sh], minlength=nep)
        tot = np.bincount(ep[m], minlength=nep)
        e5 = np.flatnonzero(cnt >= 10)
        print(f"[{tag} shallow hold1 episodes, late] episodes with >= 10 hold1 frames at lean 30-55 & wrists > 15 cm: {len(e5)}"
              f" of {np.sum(tot > 0)} episodes with hold1 rows; their start frames p50 {np.median(e_sf[e5]) if len(e5) else np.nan},"
              f" last frames p50 {np.median(e_lf[e5]) if len(e5) else np.nan}")
        sh_rows = np.flatnonzero(sh)
        if len(sh_rows):
            print(f"   shallow rows: start_frame p10/50/90 {np.percentile(sf[sh_rows], [10, 50, 90])}, kstep p50 {np.median(ks[sh_rows])},"
                  f" frames p10/50/90 {np.percentile(fr[sh_rows], [10, 50, 90])}")
