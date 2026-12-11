#!/usr/bin/env python3
"""(2) hands / self contacts / what holds the trunk, (3) waist pitch stop and load.   (hsretargeting python)

usage: python -B waist.py DIR   -> out_waist.txt
HP (and GM for comparison) late 40 % rows, settled (>= 30 steps since reset); G1 teacher commanded waist torque rebuilt from
its raw rows (kp 28.5, kd 1.81, effort 50, 4 substeps, bias not fitted: +-1.4 deg -> +-0.7 Nm).
Waist pitch X2: kp 40, kd 5, effort 48 (HP, GM), PD target = default(0) + b + a with a in [-0.64, 0.64]; stop +-0.314 rad.
cmd = mean over the 4 substeps of clip(kp (target - q_interp) - kd qd_interp, +-48)   (mjfeat tau_m).
static demand = mj_inverse, qvel = qacc = 0, contacts / limits off; ID = interval inverse dynamics (mid state, mean velocity,
finite-difference acceleration), contacts / limits off.  Without contacts and off the stop ID ~ cmd; at the stop the joint
limit supplies ID - cmd (negative = pushes the trunk back); with hands on the floor the hands supply it.
Simulator contact count k: reward residual = -0.06 k (undesired_contacts weight -3.0, dt 0.02; every body except the ankle-roll
links / foot contact points, hands included) -> number of bodies with > 1 N contact force in IsaacSim.
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from rewterms import terms  # noqa: E402

D = sys.argv[1]
C = f"{D}/cache"
REPO = "/home/cai/holosoma"
X2REF = f"{REPO}/validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "carry": (105, 210), "desc2": (210, 255), "hold2": (255, 285),
       "rise2": (285, 325)}
STOP = 0.314
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def P(x, q=(10, 50, 90), f="{:.1f}", scale=1.0):
    x = np.asarray(x, float) * scale
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "/".join("nan" for _ in q)
    return "/".join(f.format(v) for v in np.percentile(x, q))


def pct(m):
    m = np.asarray(m)
    return 100 * m.mean() if m.size else np.nan


def seg_mask(fr, names):
    m = np.zeros(len(fr), bool)
    for s in names:
        a, b = SEG[s]
        m |= (fr >= a) & (fr < b)
    return m


def load(tag, keys=None):
    z = np.load(f"{C}/{tag}.npz")
    return {k: z[k] for k in (keys or z.files)}


RAWK = ["frame", "kstep", "eid", "dones", "same_next", "bad", "act", "pact", "qo", "qd", "nqo", "nqd", "rew", "nanc", "nRt", "nbp", "nbo", "pp"]


def prep(tag, quantum):
    z = load(f"raw_{tag}", RAWK)
    mj = load(f"mj_{tag}")
    n = len(mj["lean"])
    for k in z:
        z[k] = z[k][:n]
    t = terms(z, mj, "x2", X2REF, n, "c")
    ok = (z["dones"] == 0) & z["same_next"] & (z["frame"] + 1 < 325)
    k = np.round(-t["resid"] / quantum)
    return z, mj, t, ok, k


HP, HPm, HPt, HPok, HPk = prep("HP", 0.06)
GM, GMm, GMt, GMok, GMk = prep("GM", 0.01)
PO = load("post_HP")
POG = load("post_GM")

# ------------------------------------------------------------------ validation of the rebuild
for lab, z, t, ok, k, qn in (("HP", HP, HPt, HPok, HPk, 0.06), ("GM", GM, GMt, GMok, GMk, 0.01)):
    r = t["resid"][ok]
    kk = np.round(-r / qn)
    say(f"[rebuild {lab}] reward residual on {ok.sum()} non-terminal rows: share within 2e-3 of -{qn} k {pct(np.abs(r + qn*kk) < 2e-3):.2f}%; "
        f"|r + {qn} k| p50/p99 {np.median(np.abs(r + qn*kk)):.1e}/{np.percentile(np.abs(r + qn*kk), 99):.1e}; k: "
        + ", ".join(f"{int(a)}: {100*b/len(kk):.1f}%" for a, b in zip(*np.unique(kk, return_counts=True)) if b / len(kk) > 0.0005))

fr, st = HP["frame"].astype(int), HP["kstep"] >= 30
hc = HPm["fd"][:, 0, :] < 0.005
hc1 = HPm["fd"][:, 0, :] < 0.010
FC = list(HPm["fcats"])
CATS = list(HPm["cats"])
sc = np.isfinite(HPm["sc_min"])
SELF_NS = [i for i, c in enumerate(CATS) if c != "structural"]
HANDLEG = [CATS.index(c) for c in ("hand-ownthigh", "hand-ownshin", "hand-hip", "hand-otherleg")]
ARMLEG = [CATS.index(c) for c in ("forearm-leg", "upperarm-leg")]
anyself = sc[:, SELF_NS].any(1)
floor_other = (HPm["fd"][:, 1:, :] < 0.005).any((1, 2))
geo_any = hc.any(1) | anyself | floor_other
wq = HPm["q"][:, 13]
tau = HPm["tau_m"][:, 13]
tgt = HP["act"][:, 13] + (HPm["q"][:, 13] - HP["qo"][:, 13])  # default 0 + b + a
idv = (HPm["id_valid"] == 1) & HPok
lim_pen = -2.0 * HPt["lim_wp"]  # per-step reward from the waist-pitch soft limit (dt x 100 x excess)

# ------------------------------------------------------------------ (2) hands and contacts
say("\n== (2) HP hands and contacts by segment (late 40 %, settled rows)")
say("   seg     n     | hands floor <5mm any/both <1cm any | hand low z cm p10/50/90 | other floor <5mm: forearm knee/shin | "
    "self <5mm: hand-thigh hand-shin hand-hip hand-otherleg forearm-leg arm-trunk trunk-leg | sim contact count k: k>=1 %  mean | "
    "k>=1 among rows w/o any geometric contact | hand-knee dz/L p50, dx/L p50")
for s in SEG:
    m = st & seg_mask(fr, [s])
    mo = m & HPok
    say(f"   {s:6s} {m.sum():6d} | {pct(hc[m].any(1)):5.1f}/{pct(hc[m].all(1)):5.1f} {pct(hc1[m].any(1)):5.1f} | "
        f"{P(HPm['fd'][m, 0, :].min(1), scale=100)} | {pct((HPm['fd'][m, FC.index('forearm'), :] < 0.005).any(1)):4.1f} "
        f"{pct((HPm['fd'][m, FC.index('knee_shin'), :] < 0.005).any(1)):4.1f} | "
        + " ".join(f"{pct(sc[m, CATS.index(c)]):4.1f}" for c in ("hand-ownthigh", "hand-ownshin", "hand-hip", "hand-otherleg", "forearm-leg",
                                                                "arm-trunk", "trunk-leg"))
        + f" | {pct(HPk[mo] >= 1):5.1f} {HPk[mo].mean():5.2f} | {pct(HPk[mo & ~geo_any] >= 1):5.1f} (n {np.sum(mo & ~geo_any)}) | "
        f"{np.median(PO['hk_z'][m]):5.2f} {np.median(PO['hk_x'][m]):5.2f}")
say("   (contact geometry from the bias-fitted state + MJCF collision capsules; k from the reward residual = IsaacSim bodies with > 1 N)")
mo = st & HPok & seg_mask(fr, ["desc1", "hold1", "rise1", "desc2", "hold2", "rise2"])
say(f"   stoop rows: k vs geometry: rows with hand <5 mm of the floor: k>=1 {pct(HPk[mo & hc.any(1)] >= 1):.1f}% (n {np.sum(mo & hc.any(1))}); "
    f"rows with hand-leg/arm-leg self contact <5 mm and no floor contact: k>=1 {pct(HPk[mo & sc[:, HANDLEG + ARMLEG].any(1) & ~hc.any(1)] >= 1):.1f}% "
    f"(n {np.sum(mo & sc[:, HANDLEG + ARMLEG].any(1) & ~hc.any(1))}); rows with no geometric contact: k>=1 {pct(HPk[mo & ~geo_any] >= 1):.1f}% "
    f"(n {np.sum(mo & ~geo_any)}), k = 0 {pct(HPk[mo & ~geo_any] == 0):.1f}%")
for lab, mm in (("hold1+hold2", st & seg_mask(fr, ["hold1", "hold2"])), ("rise1+rise2", st & seg_mask(fr, ["rise1", "rise2"]))):
    say(f"   {lab}: closest hand-to-leg self distance (only pairs within 5 mm are listed by the collision pass): rows with any hand within 5 mm of a "
        f"thigh/shin/hip {pct(sc[mm][:, HANDLEG].any(1)):.1f}%; forearm/upper arm within 5 mm of a leg {pct(sc[mm][:, ARMLEG].any(1)):.1f}%")
# hand positions in the heading frame relative to the knees
say("   hand low point relative to the knee origin (heading frame, / leg length; + = above / ahead), p10/50/90:")
for s in ("hold1", "rise1", "hold2", "rise2"):
    m = st & seg_mask(fr, [s])
    mg = (POG["kstep"] >= 30) & seg_mask(POG["frame"], [s])
    say(f"     {s}: HP dz {P(PO['hk_z'][m], f='{:.2f}')}, dx {P(PO['hk_x'][m], f='{:.2f}')} | GM dz {P(POG['hk_z'][mg], f='{:.2f}')}, "
        f"dx {P(POG['hk_x'][mg], f='{:.2f}')}")

# ------------------------------------------------------------------ (3) waist pitch: angle, stop, load
say("\n== (3) HP waist pitch (bias-fitted q; stop 0.314 rad = 18.0 deg; soft limit 0.9 x 0.314 = 0.283)")
say("   seg     n     | q deg p10/50/90/99 | share q in [<0.20, 0.20-0.25, 0.25-0.283, 0.283-0.30, 0.30-0.305, 0.305-0.310, >=0.310] % | "
    "q>=0.283 % | q>=0.305 % | at stop: |qd| p50 rad/s, target deg p50 | soft-limit reward p50 when > 0.283 / mean over seg")
bins = [-9, 0.20, 0.25, 0.283, 0.30, 0.305, 0.310, 9]
for s in SEG:
    m = st & seg_mask(fr, [s])
    h = np.histogram(wq[m], bins)[0] / m.sum() * 100
    ms = m & (wq >= 0.305)
    say(f"   {s:6s} {m.sum():6d} | {P(np.degrees(wq[m]), (10, 50, 90, 99))} | " + " ".join(f"{x:5.1f}" for x in h)
        + f" | {pct(wq[m] >= 0.283):5.1f} | {pct(wq[m] >= 0.305):5.1f} | {np.median(np.abs(HP['qd'][ms, 13])) if ms.sum() else np.nan:.3f}, "
        f"{np.degrees(np.median(tgt[ms])) if ms.sum() else np.nan:5.1f} | {np.median(lim_pen[m & (wq >= 0.283)]) if (m & (wq >= 0.283)).sum() else np.nan:.4f} / "
        f"{lim_pen[m].mean():.4f}")
mg_st = GM["kstep"] >= 30
say(f"   GM for comparison (all stoop segments): q>=0.283 {pct(GMm['q'][mg_st & seg_mask(GM['frame'], ['desc1','hold1','rise1','desc2','hold2','rise2']), 13] >= 0.283):.1f}%, "
    f"q>=0.305 {pct(GMm['q'][mg_st & seg_mask(GM['frame'], ['desc1','hold1','rise1','desc2','hold2','rise2']), 13] >= 0.305):.1f}%; "
    f"HP q>=0.283 {pct(wq[st & seg_mask(fr, ['desc1','hold1','rise1','desc2','hold2','rise2'])] >= 0.283):.1f}%, "
    f"q>=0.305 {pct(wq[st & seg_mask(fr, ['desc1','hold1','rise1','desc2','hold2','rise2'])] >= 0.305):.1f}%")
say("   (obs-only q, no bias fit, for the first analysis' definition: share obs q >= 0.9 x 0.314 by segment: "
    + ", ".join(f"{s} {pct(HP['qo'][st & seg_mask(fr, [s]), 13] >= 0.2826):.1f}" for s in ("hold1", "rise1", "hold2", "rise2")) + ")")

say("\n   load at the waist pitch (Nm, negative = holding the trunk back); rows: settled, non-terminal, ID valid")
say("   seg    group                 n     | static p10/50/90     | ID p10/50/90         | cmd p10/50/90        | ID - cmd p10/50/90 "
    "  | static - cmd p50 | |cmd|>24 % >36 % >=0.97ceil % at48 %")
for s in ("desc1", "hold1", "rise1", "desc2", "hold2", "rise2"):
    m = st & seg_mask(fr, [s]) & idv
    nof = ~hc.any(1)
    groups = (("all", m), ("no hand, off stop", m & nof & (wq < 0.305)), ("no hand, at stop", m & nof & (wq >= 0.305)),
              ("hand on floor", m & hc.any(1)))
    for g, mm in groups:
        if mm.sum() < 30:
            say(f"   {s:6s} {g:20s} {mm.sum():6d}")
            continue
        ceil = 40 * (0.64 + HP["qo"][mm, 13])
        say(f"   {s:6s} {g:20s} {mm.sum():6d} | {P(HPm['static_u'][mm, 1]):20s} | {P(HPm['id_u'][mm, 1]):20s} | {P(tau[mm]):20s} | "
            f"{P(HPm['id_u'][mm, 1] - tau[mm]):20s} | {np.median(HPm['static_u'][mm, 1] - tau[mm]):6.1f} | {pct(np.abs(tau[mm]) > 24):5.1f} "
            f"{pct(np.abs(tau[mm]) > 36):5.1f} {pct(np.abs(tau[mm]) >= 0.97 * ceil):5.1f} {pct(np.abs(tau[mm]) >= 47.5):4.1f}")
# stop share of the static moment
say("   share of the contact-free demand carried by the stop (no hand, at stop rows): (ID - cmd) / ID p10/50/90; and by the motor:")
for s in ("hold1", "rise1", "hold2", "rise2"):
    mm = st & seg_mask(fr, [s]) & idv & ~hc.any(1) & (wq >= 0.305)
    if mm.sum() < 30:
        continue
    sh = (HPm["id_u"][mm, 1] - tau[mm]) / HPm["id_u"][mm, 1]
    say(f"     {s}: n {mm.sum()}, stop share {P(100*sh, f='{:.0f}')}%, stop torque p50 {np.median(HPm['id_u'][mm, 1] - tau[mm]):.1f} Nm, "
        f"rows where the stop carries > 3 Nm {pct((HPm['id_u'][mm, 1] - tau[mm]) < -3):.0f}%, > 10 Nm {pct((HPm['id_u'][mm, 1] - tau[mm]) < -10):.0f}%; "
        f"action on the -0.64 bound {pct(HP['act'][mm, 13] <= -0.63):.0f}%, target p50 {np.degrees(np.median(tgt[mm])):.1f} deg")

# commanded > 24 / > 36 by segment, HP vs GM vs G1
say("\n   share of steps with |commanded waist-pitch torque| > 24 / > 36 Nm / >= 0.97 x PD ceiling (settled rows, all rows incl. terminal)")
G1z = load("raw_G1", ["frame", "kstep", "act", "qo", "qd", "nqo", "nqd", "eid", "dones", "same_next"])
G1m = load("mj_G1", ["lean", "static_u", "q"])
ng = len(G1m["lean"])
for k_ in G1z:
    G1z[k_] = G1z[k_][:ng]
KPg, KDg = 28.501246196, 1.814445687
tg = np.zeros(ng)
for kk in range(4):
    u = kk / 4
    tg += np.clip(KPg * (G1z["act"][:, 14] - (G1z["qo"][:, 14] + u * (G1z["nqo"][:, 14] - G1z["qo"][:, 14])))
                  - KDg * (G1z["qd"][:, 14] + u * (G1z["nqd"][:, 14] - G1z["qd"][:, 14])), -50, 50)
tg /= 4
gfr, gst = G1z["frame"].astype(int), G1z["kstep"] >= 30
gq = G1z["qo"][:, 14]
tau_gm = GMm["tau_m"][:, 13]
gmfr = GM["frame"].astype(int)
for s in ("desc1", "hold1", "rise1", "carry", "desc2", "hold2", "rise2"):
    m = st & seg_mask(fr, [s])
    mg = mg_st & seg_mask(gmfr, [s])
    m1 = gst & seg_mask(gfr, [s])
    say(f"   {s:6s} HP {pct(np.abs(tau[m]) > 24):5.1f} / {pct(np.abs(tau[m]) > 36):5.1f} / {pct(np.abs(tau[m]) >= 0.97*40*(0.64 + HP['qo'][m, 13])):5.1f} "
        f"(cmd p50 {np.median(tau[m]):6.1f}, static p50 {np.median(HPm['static_u'][m, 1]):6.1f}) | "
        f"GM {pct(np.abs(tau_gm[mg]) > 24):5.1f} / {pct(np.abs(tau_gm[mg]) > 36):5.1f} / {pct(np.abs(tau_gm[mg]) >= 0.97*40*(0.64 + GM['qo'][mg, 13])):5.1f} "
        f"(cmd p50 {np.median(tau_gm[mg]):6.1f}) | G1 {pct(np.abs(tg[m1]) > 24):5.1f} / {pct(np.abs(tg[m1]) > 36):5.1f} / "
        f"{pct(np.abs(tg[m1]) >= 0.97*KPg*(0.52 + gq[m1])):5.1f} (cmd p50 {np.median(tg[m1]):6.1f}, static p50 {np.median(G1m['static_u'][m1, 2]):6.1f}, "
        f"q>=0.9 stop {pct(G1m['q'][m1, 14] >= 0.9*0.52):4.1f}%)")

# per complete stoop durations
say("\n   per completed stoop (all frames of the stoop in the late-40 % rows, >= 30 steps since reset at its first frame, no termination "
    "inside): seconds p10/50/90 (and share of stoops with any)")
for lab, z, mjx, tt, qq in (("HP", HP, HPm, tau, wq), ("GM", GM, GMm, tau_gm, GMm["q"][:, 13]), ("G1", G1z, None, tg, gq)):
    e_ = z["eid"]
    f_ = z["frame"].astype(int)
    order = np.lexsort((f_, e_))
    ue, starts = np.unique(e_[order], return_index=True)
    ends = np.r_[starts[1:], len(order)]
    for name, (a, b) in {"stoop1": (0, 105), "stoop2": (210, 325)}.items():
        rows = []
        for s0, s1 in zip(starts, ends):
            idx = order[s0:s1]
            ff = f_[idx]
            sel = idx[(ff >= a) & (ff < b)]
            if len(sel) != b - a or z["kstep"][sel[0]] < 30 or np.any(np.diff(f_[sel]) != 1) or z["dones"][sel[:-1]].any():
                continue
            t_ = np.abs(tt[sel])
            run = best = 0
            for x in t_ > 24:
                run = run + 1 if x else 0
                best = max(best, run)
            r = dict(c24=(t_ > 24).sum() * 0.02, c36=(t_ > 36).sum() * 0.02, run24=best * 0.02)
            if lab == "G1":
                r["stop"] = (qq[sel] >= 0.9 * 0.52).sum() * 0.02
                r["stopload"] = np.nan
                r["hand"] = np.nan
            else:
                r["stop"] = (qq[sel] >= 0.305).sum() * 0.02
                r["soft"] = (qq[sel] >= 0.283).sum() * 0.02
                ok_ = (mjx["id_valid"][sel] == 1) & (mjx["fd"][sel, 0, :] >= 0.005).all(1) & (qq[sel] >= 0.305)
                r["stopload"] = (ok_ & ((mjx["id_u"][sel, 1] - tt[sel]) < -3)).sum() * 0.02
                r["hand"] = (mjx["fd"][sel, 0, :] < 0.005).any(1).sum() * 0.02
            rows.append(r)
        if not rows:
            continue
        R_ = {k: np.array([x[k] for x in rows]) for k in rows[0]}
        line = (f"   {lab} {name}: {len(rows)} stoops ({(b-a)*0.02:.1f} s) | |cmd|>24 {P(R_['c24'], f='{:.2f}')} s ({pct(R_['c24'] > 0):.0f}%), "
                f"longest run {P(R_['run24'], f='{:.2f}')} s | >36 {P(R_['c36'], f='{:.2f}')} s ({pct(R_['c36'] > 0):.0f}%)")
        if lab == "G1":
            line += f" | q >= 0.9 x stop(0.52) {P(R_['stop'], f='{:.2f}')} s ({pct(R_['stop'] > 0):.0f}%)"
        else:
            line += (f" | q>=0.283 {P(R_['soft'], f='{:.2f}')} s ({pct(R_['soft'] > 0):.0f}%) | at stop q>=0.305 {P(R_['stop'], f='{:.2f}')} s "
                     f"({pct(R_['stop'] > 0):.0f}%) | stop carrying > 3 Nm (no hand) {P(R_['stopload'], f='{:.2f}')} s ({pct(R_['stopload'] > 0):.0f}%) | "
                     f"hand on floor {P(R_['hand'], f='{:.2f}')} s ({pct(R_['hand'] > 0):.0f}%)")
        say(line)

# reward cost of the two options
say("\n   per-step reward cost in the stoops (settled, non-terminal rows): waist soft-limit term (-2 x excess) vs undesired contacts (-0.06 k)")
for s in ("desc1", "hold1", "rise1", "desc2", "hold2", "rise2"):
    m = st & seg_mask(fr, [s]) & HPok
    mg = mg_st & seg_mask(gmfr, [s]) & GMok
    say(f"   {s:6s} HP: soft-limit {(-2.0*HPt['lim_wp'][m]).mean():.4f}, contacts {(-0.06*HPk[m]).mean():.4f}, tracking {HPt['track'][m].mean():.4f}, "
        f"data reward {HP['rew'][m].mean():.4f} | GM: soft-limit {(-2.0*GMt['lim_wp'][mg]).mean():.4f}, contacts {(-0.01*GMk[mg]).mean():.4f}, "
        f"tracking {GMt['track'][mg].mean():.4f}, data {GM['rew'][mg].mean():.4f}")
np.savez(f"{C}/hp_k.npz", k=HPk, ok=HPok)
open(f"{D}/out_waist.txt", "w").write("\n".join(OUT) + "\n")
