#!/usr/bin/env python3
"""Hands-down share, lean and outcomes over the collection (all in-clip rows), per tenth of next_global_step.

usage: python -B timeline.py DIR TAG [TAG ...]
"""
import sys

import numpy as np


def P(x, q):
    return np.percentile(x, q) if len(x) else np.nan


def M(x):
    return 100 * x.mean() if len(x) else np.nan

D = sys.argv[1]
L = []
for tag in sys.argv[2:]:
    z = np.load(f"{D}/cache/light_{tag}.npz")
    fr, gs, ks = z["frame"], z["gs"], z["kstep"]
    hz = z["hz"]
    con = hz < 0.005
    hold = ((fr >= 30) & (fr < 60)) | ((fr >= 255) & (fr < 285))
    rise = ((fr >= 60) & (fr < 105)) | ((fr >= 285) & (fr < 325))
    desc = ((fr >= 0) & (fr < 30)) | ((fr >= 210) & (fr < 255))
    st = ks >= 30
    edges = np.linspace(gs.min(), gs.max() + 1, 21)
    L.append(f"== {tag}: per 500 iterations of the collection (next_global_step = learning iteration), settled rows (>= 30 steps since reset)")
    L.append("  bin  iterations      | holds n  lean p10/50/90   any hand<5mm both | rises: lean p50 any hand | desc: any hand | "
             "hold hazard/100 | rise hazard/100")
    for i in range(20):
        b = (gs >= edges[i]) & (gs < edges[i + 1])
        h = b & hold & st
        r = b & rise & st
        de = b & desc & st
        hh = b & hold
        rr = b & rise
        endr = b & ((z["bad"] > 0) | (z["mend"] > 0) | (z["tout"] > 0))
        me = z["mend"][endr].mean() if endr.any() else np.nan
        L.append(f"  {i:3d} {edges[i]:6.0f}-{edges[i+1]:6.0f} | {h.sum():6d} {P(z['lean'][h], 10):5.1f}/{P(z['lean'][h], 50):5.1f}/"
                 f"{P(z['lean'][h], 90):5.1f}   {M(con[h].any(1)):5.1f} {M(con[h].all(1)):5.1f} | "
                 f"{P(z['lean'][r], 50):5.1f} {M(con[r].any(1)):5.1f} | {M(con[de].any(1)):5.1f} | "
                 f"{M(z['bad'][hh]):6.2f} | {M(z['bad'][rr]):6.2f}")
    # first bin where the hold hands-down share exceeds 50 %
    L.append("")
txt = "\n".join(L)
print(txt)
open(f"{D}/out_timeline.txt", "w").write(txt + "\n")
