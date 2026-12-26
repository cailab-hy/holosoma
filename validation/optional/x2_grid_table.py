"""Tables of the X2 alpha grid (2026-12-11, x2_grid_pcs.sh) from the post-hoc evaluations of the runs on this PC.

Success = Eval/stop_reason_percent/motion_ends (absent = 0, no episode ended that way), averaged over the last 10 checkpoints (91k-100k, 4096 envs);
BT = Eval/stop_reason_percent/bad_tracking, same average. Runs whose evaluation is not complete are left out.
Only run directories created since the grid started (20261211_044858 UTC) count; when a run exists twice
(restart), the latest complete one is used.

    python validation/optional/x2_grid_table.py            markdown to stdout
    python validation/optional/x2_grid_table.py --seeds 1  only seed 1
    python validation/optional/x2_grid_table.py --tag k070s   the kick2 runs on the data set before 2026-12-26
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GRID_START = "20261211_044858"
# 2026-12-21: the largebox default data set became lb_fwd_lw3 collection seed 1. Its first offline run is
# 20261218_212537; largebox runs older than that were trained on the previous data set (same file name) and
# must not mix in, e.g. from an r3090 / r7780 tar packed before the switch.
LARGEBOX_START = "20261218_212537"
# 2026-12-26: the kick2 default became the 1.15x clip with the repaired landing (first offline run 20261225_233019); the runs on the
# data set before it (k070s, 2515170 rows) carry the tag k070s in their name (--tag k070s prints them).
# A stronger check than the time: the row count every trainer logs ("... 2521139 samples"). Runs whose train.log shows another
# count, or no count, are left out and listed on stderr (e.g. from an r3090 / r7780 tar packed before the switch).
ROWS = {"largebox": 2521139, "kick2": 2516114, "dance1": 2514554}
START = {"largebox": LARGEBOX_START, "kick2": "20261225_233019", "dance1": "20261211_044858"}
OLD_ROWS = {"k070s": 2515170}
_ROWS = re.compile(r"\((\d+) samples|cache with (\d+) samples")


def data_rows(d):
    try:
        with open(os.path.join(d, "train.log"), errors="replace") as f:
            for line in f:
                m = _ROWS.search(line)
                if m:
                    return int(m.group(1) or m.group(2))
    except OSError:
        return None
    return None


MOTIONS = {"": "largebox", "lafan_kick2_": "kick2", "lafan_dance1_": "dance1"}
METHODS = [
    ("bc", "BC"),
    ("iql", "IQL"),
    ("cql", "CQL"),
    ("aw_cql", "PRe-CQL"),
    ("hong_advantage_cql", "Hong-AW CQL"),
    ("epq", "EPQ"),
    ("acl_ql_v2", "ACL-QL v2"),
]
ALPHAS = ["0.3", "1", "2", "3", "5"]
STEPS = [str(s) for s in range(91000, 100001, 1000)]
NAME = re.compile(
    r"^(?P<ts>\d{8}_\d{6})-x2_ultra_29dof_wbt_(?P<motion>lafan_kick2_|lafan_dance1_)?(?P<tag>k070s_)?"
    r"(?P<algo>bc|iql|cql|aw_cql|hong_advantage_cql|epq|acl_ql_v2)(_alpha(?P<alpha>\d+p\d+))?_seed(?P<seed>\d)-locomotion$"
)


def collect(tag=None):
    runs = {}  # (motion, algo, alpha, seed) -> (ts, success, bt)
    for d in glob.glob(os.path.join(ROOT, "logs", "WholeBodyTracking", "*-x2_ultra_29dof_wbt*_seed[1-5]-locomotion")):
        m = NAME.match(os.path.basename(d))
        if not m or (m["tag"] or "").rstrip("_") != (tag or ""):
            continue
        motion = MOTIONS[m["motion"] or ""]
        if m["ts"] < (GRID_START if tag else START[motion]):
            continue
        rows, want = data_rows(d), OLD_ROWS[tag] if tag else ROWS[motion]
        if rows != want:
            print(f"left out ({motion} data rows {rows}, expected {want}): {os.path.basename(d)}", file=sys.stderr)
            continue
        try:
            evals = json.load(open(os.path.join(d, "posthoc_eval.json")))["evals"]
        except (OSError, ValueError, KeyError):
            continue
        if not all(s in evals for s in STEPS):
            continue
        algo = m["algo"]
        alpha = "-" if algo in ("bc", "iql") else ("5" if m["alpha"] is None else m["alpha"].replace("p", ".").removesuffix(".0"))
        key = (motion, algo, alpha, int(m["seed"]))
        succ = statistics.mean(evals[s].get("Eval/stop_reason_percent/motion_ends", 0.0) for s in STEPS)
        bt = statistics.mean(evals[s].get("Eval/stop_reason_percent/bad_tracking", 0.0) for s in STEPS)
        if key not in runs or m["ts"] > runs[key][0]:
            runs[key] = (m["ts"], succ, bt)
    return runs


def cell(vals):
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.1f}"
    return f"{statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f} (n={len(vals)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--tag", choices=sorted(OLD_ROWS), help="runs of an older default data set instead of the present ones")
    args = ap.parse_args()
    seeds = {int(s) for s in args.seeds.split(",")}
    runs = {k: v for k, v in collect(args.tag).items() if k[3] in seeds}
    print(f"X2 alpha grid: {len(runs)} evaluated runs, seeds {sorted({k[3] for k in runs})}. "
          "Success % (motion completed), mean over checkpoints 91k-100k; BT = bad-tracking termination %.\n")
    for motion in ("kick2", "largebox", "dance1"):
        if args.tag and not any(k[0] == motion for k in runs):
            continue
        print(f"### {motion}{' (' + args.tag + ')' if args.tag else ''}\n")
        print("| method | " + " | ".join(f"α={a}" for a in ALPHAS) + " |")
        print("|---|" + "---|" * len(ALPHAS))
        for algo, label in METHODS:
            if algo in ("bc", "iql"):
                vals = [v[1] for k, v in runs.items() if k[:3] == (motion, algo, "-")]
                print(f"| {label} | {cell(vals)} (no α) |" + " |" * (len(ALPHAS) - 1))
                continue
            row = [cell([v[1] for k, v in runs.items() if k[:3] == (motion, algo, a)]) for a in ALPHAS]
            print(f"| {label} | " + " | ".join(row) + " |")
        print()
        print("BT %:\n")
        print("| method | " + " | ".join(f"α={a}" for a in ALPHAS) + " |")
        print("|---|" + "---|" * len(ALPHAS))
        for algo, label in METHODS:
            if algo in ("bc", "iql"):
                vals = [v[2] for k, v in runs.items() if k[:3] == (motion, algo, "-")]
                print(f"| {label} | {cell(vals)} (no α) |" + " |" * (len(ALPHAS) - 1))
                continue
            row = [cell([v[2] for k, v in runs.items() if k[:3] == (motion, algo, a)]) for a in ALPHAS]
            print(f"| {label} | " + " | ".join(row) + " |")
        print()


if __name__ == "__main__":
    main()
