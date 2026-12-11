#!/usr/bin/env python3
"""Waist-pitch stop: resting vs arriving rows, stop load split into static and dynamic parts, stop entries per stoop.
usage: python -B stopcheck.py DIR -> out_stopcheck.txt"""
import sys

import numpy as np

D = sys.argv[1]
C = f"{D}/cache"
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def P(x, q=(10, 50, 90), f="{:.1f}"):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "/".join(f.format(v) for v in np.percentile(x, q)) if len(x) else "nan"


z = np.load(f"{C}/raw_HP.npz")
mj = np.load(f"{C}/mj_HP.npz")
n = len(mj["lean"])
r = {k: z[k][:n] for k in ("frame", "kstep", "eid", "dones", "same_next", "qd", "nqd", "act", "qo")}
q, nq = mj["q"][:, 13], mj["nq"][:, 13]
qd, nqd = r["qd"][:, 13], r["nqd"][:, 13]
tau = mj["tau_m"][:, 13]
st_, idu = mj["static_u"][:, 1], mj["id_u"][:, 1]
hc = (mj["fd"][:, 0, :] < 0.005).any(1)
fr = r["frame"].astype(int)
ok = (r["kstep"] >= 30) & (r["dones"] == 0) & r["same_next"] & (mj["id_valid"] == 1) & ~hc
stoop = ((fr >= 0) & (fr < 105)) | ((fr >= 210) & (fr < 325))
S = 0.305
groups = {
    "resting (q, q' >= 0.305, |qd|, |qd'| < 0.05)": (q >= S) & (nq >= S) & (np.abs(qd) < 0.05) & (np.abs(nqd) < 0.05),
    "arriving (q < 0.305 -> q' >= 0.305)": (q < S) & (nq >= S),
    "at stop, moving (|qd| or |qd'| >= 0.05)": (q >= S) & (nq >= S) & ((np.abs(qd) >= 0.05) | (np.abs(nqd) >= 0.05)),
    "leaving (q >= 0.305 -> q' < 0.305)": (q >= S) & (nq < S),
    "off stop control (q, q' < 0.28)": (q < 0.28) & (nq < 0.28),
}
say("HP stoop rows (frames 0-104, 210-324), settled, non-terminal, ID valid, no hand within 5 mm of the floor; waist pitch Nm (negative = back)")
say("   group                                         n      | static p10/50/90   | ID p10/50/90          | cmd p10/50/90       | static-cmd p10/50/90 | ID-cmd p10/50/90     | qd p50 / qd' p50 rad/s")
for g, m in groups.items():
    mm = ok & stoop & m
    say(f"   {g:45s} {mm.sum():6d} | {P(st_[mm]):18s} | {P(idu[mm]):21s} | {P(tau[mm]):19s} | {P(st_[mm] - tau[mm]):20s} | {P(idu[mm] - tau[mm]):20s} | "
        f"{np.median(qd[mm]):.3f} / {np.median(nqd[mm]):.3f}")
mm = ok & stoop & (q < S) & (nq >= S)
say(f"   arriving rows: waist velocity before the step p10/50/90 {P(qd[mm], f='{:.2f}')} rad/s")
# share of the stop time that is resting vs moving
at = ok & stoop & (q >= S)
say(f"   rows at the stop (q >= 0.305): {at.sum()}; resting {100*np.mean(((nq >= S) & (np.abs(qd) < 0.05) & (np.abs(nqd) < 0.05))[at]):.1f}%")
# static demand vs PD ceiling at the stop
ceil = -40 * (0.64 + r["qo"][:, 13])
mres = ok & stoop & groups["resting (q, q' >= 0.305, |qd|, |qd'| < 0.05)"]
say(f"   resting rows: static demand beyond the PD ceiling (static < ceiling) {100*np.mean(st_[mres] < ceil[mres]):.1f}%; static - ceiling p10/50/90 "
    f"{P(st_[mres] - ceil[mres])} Nm; cmd - ceiling p50 {np.median(tau[mres] - ceil[mres]):.1f}; action on the -0.64 bound {100*np.mean(r['act'][mres, 13] <= -0.63):.1f}%")
mo = ok & stoop & (q < 0.28)
say(f"   off-stop rows (q < 0.28): static demand beyond the ceiling at q {100*np.mean(st_[mo] < ceil[mo]):.1f}%")
# entries per stoop
e_ = r["eid"]
order = np.lexsort((fr, e_))
ue, starts = np.unique(e_[order], return_index=True)
ends = np.r_[starts[1:], len(order)]
for name, (a, b) in {"stoop1": (0, 105), "stoop2": (210, 325)}.items():
    ent, dur, tot = [], [], []
    for s0, s1 in zip(starts, ends):
        idx = order[s0:s1]
        ff = fr[idx]
        sel = idx[(ff >= a) & (ff < b)]
        if len(sel) != b - a or r["kstep"][sel[0]] < 30 or r["dones"][sel[:-1]].any():
            continue
        x = (q[sel] >= S).astype(int)
        d_ = np.diff(np.r_[0, x, 0])
        st0, en0 = np.flatnonzero(d_ == 1), np.flatnonzero(d_ == -1)
        ent.append(len(st0))
        dur += list((en0 - st0) * 0.02)
        tot.append(x.sum() * 0.02)
    ent = np.array(ent)
    say(f"   {name}: {len(ent)} completed stoops; stop entries per stoop p10/50/90 {P(ent, f='{:.0f}')} (0: {100*np.mean(ent == 0):.0f}%, >= 3: "
        f"{100*np.mean(ent >= 3):.0f}%); duration per entry p10/50/90 {P(dur, f='{:.2f}')} s, max {max(dur):.2f} s; total {P(tot, f='{:.2f}')} s")
open(f"{D}/out_stopcheck.txt", "w").write("\n".join(OUT) + "\n")
