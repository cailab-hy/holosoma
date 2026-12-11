#!/usr/bin/env python3
"""Behaviour of the W48 teacher in the stoops (vs CAP), from cache/feat_*.npz.  usage: python -B analyze.py DIR"""
import sys

import numpy as np

D = sys.argv[1]
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "carry": (105, 210), "desc2": (210, 255),
       "hold2": (255, 285), "rise2": (285, 325)}
STOOP = ["hold1", "rise1", "hold2", "rise2"]
LIM, SOFT = 0.314, 0.9 * 0.314
DT = 0.02
J = {"hipP": (0, 6), "hipR": (1, 7), "knee": (3, 9), "ankP": (4, 10), "waistP": (13,), "waistR": (14,)}


def pct(x, p=(10, 50, 90), f="{:6.1f}"):
    if len(x) == 0:
        return "  n/a"
    return "/".join(f.format(v) for v in np.percentile(x, p))


def load(tag):
    d = dict(np.load(f"{D}/cache/feat_{tag}.npz"))
    gs = d["gs"]
    d["late"] = gs >= np.quantile(gs, 0.6)
    d["arr"] = d["start_frame"].astype(int) <= d["frame"].astype(int) - 30
    d["bias_p"] = d["wp_true"] - (d["q15"][:, 13] - d["default"][13])
    d["tgt_p"] = d["a3"][:, 1] + d["default"][13] + d["bias_p"]  # absolute PD target (default 0 + per-env bias)
    return d


def segmask(d, s, late=True, arr=True):
    lo, hi = SEG[s]
    fr = d["frame"].astype(int)
    m = (fr >= lo) & (fr < hi)
    if late:
        m &= d["late"]
    if arr:
        m &= d["arr"]
    return m


W, C = load("W48"), load("CAP")
ref = W["ref_jp"]

print("=" * 30, "1. posture in the stoops (late 40%, episodes started >= 30 frames earlier)")
for tag, d in (("W48", W), ("CAP", C)):
    print(f"--- {tag}")
    print("seg     n      | lean ref | lean p10/25/50/75/90         | head z p10/50/90 cm | hand lo p10/50/90 cm | <1cm  <3cm |"
          " elbow lo p10/50/90 | knee z p50 | torso z p50 | foot tilt p50/p90 | heel/toe p90 cm | flat%")
    for s in ["desc1"] + STOOP:
        m = segmask(d, s)
        hand = np.minimum(d["hand_lo_L"][m], d["hand_lo_R"][m]) * 100
        elb = np.minimum(d["elb_lo_L"][m], d["elb_lo_R"][m]) * 100
        tilt = np.maximum(d["foot_tilt_L"][m], d["foot_tilt_R"][m])
        ht = np.maximum.reduce([d["heel_L"][m], d["toe_L"][m], d["heel_R"][m], d["toe_R"][m]]) * 100
        flat = (tilt < 5) & (ht < 1.5)
        print(f"{s:6s} {m.sum():7d} |          | {pct(d['lean'][m], (10, 25, 50, 75, 90), '{:5.0f}')} | {pct(d['z_head'][m]*100, f='{:5.0f}')} |"
              f" {pct(hand, f='{:5.1f}')} | {100*np.mean(hand<1):4.1f} {100*np.mean(hand<3):4.1f} | {pct(elb, f='{:5.1f}')} |"
              f" {np.median(np.minimum(d['z_knee_L'][m], d['z_knee_R'][m]))*100:5.1f} | {np.median(d['z_torso'][m])*100:5.1f} |"
              f" {np.median(tilt):4.1f}/{np.percentile(tilt, 90):4.1f} | {np.percentile(ht, 90):4.1f} | {100*flat.mean():4.0f}")

# reference lean per segment from clip torso quats
def ref_lean(clip):
    mo = np.load(clip)
    bn = list(mo["body_names"])
    q = mo["body_quat_w"][:, bn.index("torso_link")]
    w, x, y, z = q.T
    r22 = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(r22, -1, 1)))
FIX = "/home/cai/holosoma/validation/results/x2_largebox_reference_fix/feetcom"
RL = {"W48": ref_lean(f"{FIX}/orig_fixed/sub3_largebox_003_mj.npz"), "CAP": ref_lean(f"{FIX}/cap22_fixed/sub3_largebox_003_mj.npz")}
print("reference lean by segment (min/median/max):", {t: {s: f"{RL[t][a:b].min():.0f}/{np.median(RL[t][a:b]):.0f}/{RL[t][a:b].max():.0f}" for s, (a, b) in SEG.items()} for t in RL})

print("\n--- W48 lean histogram per segment (10-deg bins, % of rows) and per-episode spread")
bins = np.arange(0, 121, 10)
for s in STOOP:
    m = segmask(W, s)
    h, _ = np.histogram(W["lean"][m], bins)
    print(f"{s:6s} " + " ".join(f"{b:3d}-:{100*v/m.sum():4.1f}" for b, v in zip(bins[:-1], h)))
    # per-episode mean and within-episode std
    e = W["eid"][m]
    u, inv = np.unique(e, return_inverse=True)
    cnt = np.bincount(inv)
    mu = np.bincount(inv, W["lean"][m]) / cnt
    sd = np.sqrt(np.maximum(np.bincount(inv, W["lean"][m] ** 2) / cnt - mu ** 2, 0))
    ok = cnt >= 15
    print(f"        episodes with >=15 rows: {ok.sum()}, per-episode mean lean p5/25/50/75/95 {pct(mu[ok], (5, 25, 50, 75, 95), '{:4.0f}')}, "
          f"within-episode std p50/p90 {pct(sd[ok], (50, 90), '{:4.1f}')}")
    # lean vs frame within segment (ref vs robot)
    lo, hi = SEG[s]
    fr = W["frame"][m].astype(int)
    pts = []
    for f0 in range(lo, hi, max(1, (hi - lo) // 6)):
        mm = fr == f0
        if mm.sum() > 20:
            pts.append(f"f{f0}: ref {RL['W48'][f0]:.0f} robot {np.median(W['lean'][m][mm]):.0f} (p10 {np.percentile(W['lean'][m][mm],10):.0f} p90 {np.percentile(W['lean'][m][mm],90):.0f})")
    print("        " + "; ".join(pts))
print("lean p50 hold1/hold2 by collection decile (all arrived rows, not only late):")
gs = W["gs"]
dec = np.minimum((10 * (gs - gs.min()) / (gs.max() - gs.min() + 1)).astype(int), 9)
for s in ("hold1", "hold2"):
    m0 = segmask(W, s, late=False)
    print(f"  {s}: " + " ".join(f"{k}:{np.median(W['lean'][m0 & (dec==k)]):.0f}" if (m0 & (dec == k)).sum() > 50 else f"{k}:-" for k in range(10)))

print("\n" + "=" * 30, "2. waist pitch (bias-free angle from pelvis-in-torso orientation; target = default + per-env bias + action)")
b = W["bias_p"]
print(f"per-env dof-pos bias recovered: p0.1/50/99.9 {pct(b, (0.1, 50, 99.9), '{:+.4f}')} rad (config range +-0.025)")
for tag, d, lim in (("W48", W, 48.0), ("CAP", C, 24.0)):
    print(f"--- {tag} (effort limit {lim:.0f} Nm, kp 40, kd 5; torque from pre-step state [mean over 4 substeps])")
    for s in ["desc1"] + STOOP + ["carry"]:
        m = segmask(d, s)
        q = d["wp_true"][m]
        t = d["tgt_p"][m]
        t0, tm = d["tau_p0"][m], d["tau_pm"][m]
        print(f"{s:6s} n {m.sum():6d} | q deg p1/10/50/90/99 {pct(np.degrees(q), (1, 10, 50, 90, 99), '{:5.1f}')}; >soft(16.2) {100*np.mean(q>SOFT):4.1f}% "
              f">=17.8 {100*np.mean(q>=LIM-0.003):4.1f}% <-16.2 {100*np.mean(q<-SOFT):4.1f}%")
        print(f"       target deg p1/10/50/90/99 {pct(np.degrees(t), (1, 10, 50, 90, 99), '{:6.1f}')}; < -18 {100*np.mean(t<-LIM):4.1f}%  < -34.4 {100*np.mean(t<-0.6):4.1f}%  "
              f"at -bound {100*np.mean(d['a3'][m,1] < -0.88 if tag=='W48' else d['a3'][m,1] < -0.312):4.1f}%  > +18 {100*np.mean(t>LIM):4.1f}%  > +34.4 {100*np.mean(t>0.6):4.1f}%  "
              f"at +bound {100*np.mean(d['a3'][m,1] > 0.88 if tag=='W48' else d['a3'][m,1] > 0.312):4.1f}%")
        print(f"       tau Nm p1/10/50/90/99 {pct(t0, (1, 10, 50, 90, 99))} [{pct(tm, (1, 10, 50, 90, 99))}]; |tau|>24 {100*np.mean(np.abs(t0)>24):4.1f}% [{100*np.mean(np.abs(tm)>24):4.1f}%]"
              f"  >36 {100*np.mean(np.abs(t0)>36):4.1f}% [{100*np.mean(np.abs(tm)>36):4.1f}%]  at clip {100*np.mean(np.abs(t0)>=lim-1e-3):4.1f}% [{100*np.mean(np.abs(tm)>=lim-1e-3):4.1f}%]"
              f"  tau>0 (forward) {100*np.mean(t0>0):4.1f}%")
        fw = (t > LIM)
        if fw.any():
            atstop = q > LIM - 0.01
            print(f"       target > +18 deg: {100*fw.mean():.1f}% of rows; of these waist at the forward stop (>17.4 deg) {100*np.mean(atstop[fw]):.0f}%, "
                  f"tau p50 {np.median(t0[fw]):+.1f} Nm, lean p50 {np.median(d['lean'][m][fw]):.0f} (vs {np.median(d['lean'][m]):.0f} overall)")
# by collection phase for W48 holds
print("W48 hold rows (hold1+hold2): |tau|>24 and at-clip share by collection decile (arrived rows):")
for k in range(10):
    m = (segmask(W, "hold1", late=False) | segmask(W, "hold2", late=False)) & (dec == k)
    if m.sum() > 100:
        print(f"  decile {k}: n {m.sum():6d} |tau|>24 {100*np.mean(np.abs(W['tau_p0'][m])>24):4.1f}% clip {100*np.mean(np.abs(W['tau_p0'][m])>=47.999):4.1f}%"
              f" target<-18 {100*np.mean(W['tgt_p'][m]<-LIM):4.1f}% target>+18 {100*np.mean(W['tgt_p'][m]>LIM):4.1f}% lean {np.median(W['lean'][m]):.0f}")

print("\n" + "=" * 30, "3b. waist roll / yaw torque use (late, arrived)")
for tag, d, lim in (("W48", W, 48.0), ("CAP", C, 24.0)):
    for s in STOOP:
        m = segmask(d, s)
        r = d["tau_r0"][m]
        print(f"{tag} {s:6s} roll tau |.| p50/90/99 {pct(np.abs(r), (50, 90, 99))} Nm, >24 {100*np.mean(np.abs(r)>24):4.1f}%, at clip {100*np.mean(np.abs(r)>=lim-1e-3):4.1f}%;"
              f" roll angle |.| p50/99 {pct(np.degrees(np.abs(d['wr_true'][m])), (50, 99))} deg; yaw tau |.| p99 {np.percentile(np.abs(d['tau_y0'][m]), 99):.1f}")

print("\n" + "=" * 30, "4. joint tracking error q - q_ref (deg; late, arrived; waist pitch bias-free)")
print("tag seg   | " + " | ".join(f"{k:>6s} mean/|p50|/|p90|" for k in ("hipP", "knee", "ankP", "hipR", "waistP")))
for s in STOOP + ["desc1", "desc2"]:
    for tag, d in (("W48", W), ("CAP", C)):
        m = segmask(d, s)
        row = []
        for k in ("hipP", "knee", "ankP", "hipR", "waistP"):
            if k == "waistP":
                e = np.degrees(d["wp_true"][m] - d["qref15"][m, 13])
            else:
                e = np.degrees(np.concatenate([d["q15"][m, i] - d["qref15"][m, i] for i in J[k]]))
            row.append(f"{e.mean():+6.1f}/{np.median(np.abs(e)):5.1f}/{np.percentile(np.abs(e), 90):5.1f}")
        print(f"{tag} {s:6s}| " + " | ".join(row))
print("absolute joint angles p50 (deg) robot vs ref:")
for s in STOOP:
    for tag, d in (("W48", W), ("CAP", C)):
        m = segmask(d, s)
        print(f"  {tag} {s}: " + ", ".join(
            f"{k} {np.degrees(np.median(d['q15'][m, J[k][0]])):5.0f}/{np.degrees(np.median(d['qref15'][m, J[k][0]])):5.0f}" for k in ("hipP", "knee", "ankP"))
              + f", waistP {np.degrees(np.median(d['wp_true'][m])):5.1f}/{np.degrees(np.median(d['qref15'][m, 13])):5.1f}")

print("\n" + "=" * 30, "6. full runs: seconds per stoop with |commanded waist-pitch torque| above 24 / 36 Nm")
for tag, d in (("W48", W), ("CAP", C)):
    eid = d["eid"]
    last = np.r_[eid[1:] != eid[:-1], True]
    ends = np.flatnonzero(last)
    starts = np.r_[0, ends[:-1] + 1]
    full = (d["frame"][starts] == -100) & (d["mend"][ends] == 1)
    late_ep = d["late"][starts]
    for per, sel in (("late", full & late_ep), ("all", full)):
        res = {k: [] for k in ("s1_24", "s1_36", "s2_24", "s2_36", "s1_24run", "s2_24run", "s1_36run", "s2_36run", "s1_mean", "s2_mean",
                               "s1_24m", "s2_24m", "s1_36m", "s2_36m", "s1_max", "s2_max")}
        for st, en in zip(starts[sel], ends[sel]):
            fr = d["frame"][st:en + 1].astype(int)
            t0 = d["tau_p0"][st:en + 1]
            tm = d["tau_pm"][st:en + 1]
            for nm, (lo, hi) in (("s1", (0, 105)), ("s2", (210, 325))):
                mm = (fr >= lo) & (fr < hi)
                for th in (24, 36):
                    x = np.abs(t0[mm]) > th
                    res[f"{nm}_{th}"].append(x.sum() * DT)
                    res[f"{nm}_{th}m"].append((np.abs(tm[mm]) > th).sum() * DT)
                    # longest continuous stretch
                    best = cur = 0
                    for v in x:
                        cur = cur + 1 if v else 0
                        best = max(best, cur)
                    res[f"{nm}_{th}run"].append(best * DT)
                res[f"{nm}_mean"].append(np.mean(np.abs(tm[mm])))
                res[f"{nm}_max"].append(np.max(np.abs(tm[mm])))
        n = sel.sum()
        if n == 0:
            continue
        r = {k: np.array(v) for k, v in res.items()}
        print(f"{tag} {per}: {n} full runs (stoop1 = frames 0-104 = 2.1 s, stoop2 = frames 210-324 = 2.3 s)")
        for nm in ("s1", "s2"):
            print(f"   {nm}: time |tau|>24 Nm p10/50/90 {pct(r[nm+'_24'], f='{:4.2f}')} s [substep-mean {pct(r[nm+'_24m'], f='{:4.2f}')}], longest stretch {pct(r[nm+'_24run'], f='{:4.2f}')} s;"
                  f" >36 Nm {pct(r[nm+'_36'], f='{:4.2f}')} s [{pct(r[nm+'_36m'], f='{:4.2f}')}], longest {pct(r[nm+'_36run'], f='{:4.2f}')} s;"
                  f" mean |tau| {pct(r[nm+'_mean'], f='{:4.1f}')} Nm, max {pct(r[nm+'_max'], f='{:4.1f}')}")
        if tag == "W48" and per == "late":
            np.savez(f"{D}/cache/fullruns_W48.npz", starts=starts[sel], ends=ends[sel])
