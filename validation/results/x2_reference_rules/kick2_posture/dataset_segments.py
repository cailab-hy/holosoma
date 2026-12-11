#!/usr/bin/env python3
"""kick2 data sets: failures per clip segment with the episode counts behind them (h5py; IsaacSim python).

compare_dataset.py gives one hazard per kick (clip frames 80-145 and 200-245) without the number of episodes. Here, for
the late part of each run (episodes ending in the last 30 %, and in the last 10 %): of the episodes that are alive at
the first frame of a segment (started before it), how many end in bad tracking inside it, with the binomial standard
error. Segments: kick 1 (80-145), the step before kick 2 (166-203), kick 2 as in compare_dataset.py (200-245), kick 2
with the frames after the landing (204-260), the rest of the clip (261-401).

usage: python dataset_segments.py [OUT.txt]   (do not overwrite dataset_segments.txt: it holds the removed sets)
"""
import os
import sys

import h5py
import numpy as np

OD = "/home/cai/holosoma/offline_data"
X = f"{OD}/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256"
# k070 / k070p were removed on 2026-12-11 (their numbers are in dataset_segments.txt); k070s is the confirmed data set.
SETS = {"k070": f"{X}_rules1210_k070_e48_dataset.h5", "k070p": f"{X}_rules1211_k070p_e48_dataset.h5", "k070s": f"{X}_dataset.h5"}
SEGS = {"kick 1 (80-145)": (80, 145), "step before kick 2 (166-203)": (166, 203), "kick 2 (200-245)": (200, 245),
        "kick 2 + after landing (204-260)": (204, 260), "rest (261-401)": (261, 401)}
PRE = 100


def main():
    lines = []
    for name, path in SETS.items():
        if not os.path.isfile(path):
            lines.append(f"=== {name}  {path}: not on disk, skipped")
            continue
        with h5py.File(path, "r") as f:
            n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
            r = lambda k: np.asarray(f[k][:n]).reshape(-1)  # noqa: E731
            ep, step, gs, bad = r("episode_id"), r("motion_time_step"), r("next_global_step"), r("next_done_bad_tracking") > 0
        first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
        last = np.r_[first[1:], n] - 1
        s0, s1, fail = step[first], step[last], bad[last]
        lines.append(f"=== {name}  {path}")
        for tag, frac in (("last 30 %", 0.7), ("last 10 %", 0.9)):
            late = gs[last] >= frac * gs.max()
            lines.append(f" episodes ending in the {tag} of the run: {int(late.sum())}")
            for seg, (a, b) in SEGS.items():
                lo, hi = a + PRE, b + PRE
                alive = late & (s0 < lo) & (s1 >= lo)
                k, m = int((alive & fail & (s1 <= hi)).sum()), int(alive.sum())
                p = k / max(m, 1)
                lines.append(f"   {seg:34s} {k:4d} / {m:4d} = {100 * p:5.1f} % (+- {100 * np.sqrt(p * (1 - p) / max(m, 1)):.1f})")
    text = "\n".join(lines)
    print(text)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text + "\n")


if __name__ == "__main__":
    main()
