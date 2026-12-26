#!/usr/bin/env python3
"""Time and disk of the X2 grid on the three PCs, from the job lists of x2_grid_pcs.sh minus what this PC has finished. python3 -B plan.py <x2_grid_pcs.sh>
Minutes per run = training + evaluation on the main PC with three runs at a time (measured 12/11-12/15); the speeds of the other two PCs are estimates of 12/11, never measured."""
import collections, datetime as dt, glob, json, os, re, subprocess, sys
R = "/home/cai/holosoma"; W = f"{R}/logs/WholeBodyTracking"; G = sys.argv[1]
MIN = {"bc": 83 + 12, "iql": 131 + 13, "cql": 123 + 17, "aw_cql": 129 + 26, "hong_advantage_cql": 167 + 17, "epq": 157 + 17, "acl_ql_v2": 269 + 26}
GB = {"bc": .30, "iql": 2.87}; SLOTS = {"main": (3, 3.0, 3.0, 3.0), "r3090": (2, 1.5, 1.2, 1.8), "r7780": (1, 1.0, 0.8, 1.2)}      # workers, slots of the main PC: estimate, low, high
PRE = {"x2_kick2": ("x2_ultra_29dof_wbt_lafan_kick2_", "x2_ultra_29dof_wbt_lafan_kick2_r8k1flat115r_s1_"), "x2_largebox": ("x2_ultra_29dof_wbt_",), "x2_dance1": ("x2_ultra_29dof_wbt_lafan_dance1_",)}; ROWS = {"x2_kick2": 2516114, "x2_largebox": 2521139, "x2_dance1": 2514554}
def rows(d):
    m = re.search(rb"(?:cache with |\()(\d+) samples", open(f"{d}/train.log", "rb").read(4_000_000)) if os.path.isfile(f"{d}/train.log") else None; return int(m[1]) if m else None
def done(seed, ds, algo, a):      # finished or in training right now
    al = "" if a in ("-", "5") else "_alpha" + (a if "." in a else a + ".0").replace(".", "p")
    return any(rows(d) == ROWS[ds] for p in PRE[ds] for d in glob.glob(f"{W}/*-{p}{algo}{al}_seed{seed}-locomotion"))
T0 = dt.datetime.now(); tot = collections.Counter()
for pc, (n, s, lo, hi) in SLOTS.items():
    J = [l.split() for l in subprocess.run(["bash", G, "jobs", pc], capture_output=True, text=True, check=True).stdout.split("\n") if l]
    ph = lambda j: 3 if j[1] == "x2_dance1" else 1 if j[2] in ("cql", "aw_cql") else 2  # noqa: E731
    left = [j for j in J if not (pc == "main" and done(*j))]; c = collections.Counter(ph(j) for j in left); h = collections.Counter()
    for j in left: h[ph(j)] += MIN[j[2]] / 60
    gb = sum(GB.get(j[2], 2.23) for j in left); gb2 = sum(GB.get(j[2], 2.23) for j in left if ph(j) < 3)
    print(f"{pc:6s} jobs {len(J)}, left {len(left)}: " + ", ".join(f"step {k} {c[k]} runs {h[k]:.0f} h of one place = {h[k] / s / 24:.1f} days" + (f" [{h[k] / hi / 24:.1f}-{h[k] / lo / 24:.1f}]" if lo != hi else "") for k in (1, 2, 3)))
    a = 0
    for k in (1, 2, 3): a += h[k] / s / 24; print(f"         end of step {k}: {a:.1f} days after the start" + (f" [{sum(h[q] for q in range(1, k + 1)) / hi / 24:.1f}-{sum(h[q] for q in range(1, k + 1)) / lo / 24:.1f}]" if lo != hi else ""))
    print(f"         disk {gb:.0f} GB ({gb2:.0f} without dance1)"); tot["h"] += sum(h.values()); tot["n"] += len(left)
print(dict(tot))
