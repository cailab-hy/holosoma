#!/usr/bin/env python3
"""kick2 data sets collected on the posture-edited references (k070p, k070s) against the G1 data set and the earlier X2 kick2
data sets, with the definitions of ../compare_g1_x2_datasets.py (late 30 %, full clip, segment hazard, tracking error
without done rows).

usage (repo root, IsaacSim python):
  python validation/results/x2_reference_rules/kick2_posture/compare_dataset.py OUT_DIR
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compare_g1_x2_datasets import MOTIONS, OD, stats  # noqa: E402

X = f"{OD}/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256"
SETS = {
    "G1": MOTIONS["kick2"]["G1"],
    "X2 12/7 refB": f"{X}_dataset.h5",
    "X2 rules 60 cm": f"{X}_rules1210_k060_e48_dataset.h5",
    "X2 rules 70 cm (k070)": f"{X}_rules1210_k070_e48_dataset.h5",
    "X2 posture (k070p)": f"{X}_rules1211_k070p_e48_dataset.h5",
    "X2 posture + step (k070s)": f"{X}_dataset.h5",  # the confirmed data set (default name since 2026-12-11)
}


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    old = json.load(open(f"{out_dir}/dataset_compare.json")) if os.path.exists(f"{out_dir}/dataset_compare.json") else {}
    res = {}
    for name, path in SETS.items():
        if name in old:  # a finished data set does not change: its numbers are kept from the earlier call
            res[name] = old[name]
            print(f"[kept] {name}", file=sys.stderr, flush=True)
            continue
        if not os.path.exists(path):
            print(f"[miss] {name}: {path}", file=sys.stderr, flush=True)
            continue
        res[name] = stats(path, MOTIONS["kick2"]["segs"])
        print(f"[done] {name}", file=sys.stderr, flush=True)
    json.dump(res, open(f"{out_dir}/dataset_compare.json", "w"), indent=1)
    L = ["| data | late episodes | full-clip survival (full / started before the clip) | kick 1 hazard | kick 2 hazard | lowest bin pass % (bin) |"
         " episodes | length mean / median | rows from full-clip episodes | body error cm (mean / p90) | root ori rad (p50 / p90) | return of a full clip |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in res.items():
        lp = np.array(s["late_pass_bins"])
        sg = list(s["segs"].values())
        e = s["err"]
        L.append(f"| {name} | {s['late_eps']:,} | {s['late_full_clip_pct']:.1f} % ({s['late_full_clip']} / {s['late_started_before_clip']}) | "
                 f"{sg[0]:.1f} % | {sg[1]:.1f} % | {lp.min():.0f} ({int(lp.argmin())}) | {s['episodes']:,} | {s['len_mean']:.0f} / {s['len_median']:.0f} | "
                 f"{s['rows_from_full_clip_ep']:.1f} % | {100 * e['body_pos_mean']['mean']:.1f} / {100 * e['body_pos_mean']['p90']:.1f} | "
                 f"{e['root_ori']['p50']:.2f} / {e['root_ori']['p90']:.2f} | {s['return_full_clip_late']:.1f} |")
    L += ["", "Late pass % per phase bin (20 bins over the motion timeline, prepend included):", "",
          "| data | " + " | ".join(str(k) for k in range(20)) + " |", "|---|" + "---|" * 20]
    for name, s in res.items():
        L.append(f"| {name} | " + " | ".join(f"{x:.0f}" for x in s["late_pass_bins"]) + " |")
    L += ["", "Full-clip survival of the episodes ending in each tenth of the run (%):", "",
          "| data | " + " | ".join(f"{10 * k}-{10 * k + 10}" for k in range(10)) + " |", "|---|" + "---|" * 10]
    for name, s in res.items():
        L.append(f"| {name} | " + " | ".join(f"{x:.1f}" for x in s["full_clip_by_tenth"]) + " |")
    text = "\n".join(L) + "\n"
    open(f"{out_dir}/dataset_compare.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
