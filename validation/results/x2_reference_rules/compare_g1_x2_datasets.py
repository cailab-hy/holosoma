#!/usr/bin/env python3
"""G1 against X2 FastSAC episode datasets, motion by motion, with one set of definitions for all three motions.

  late            episodes whose last row has next_global_step >= 0.7 x max (the last 30 % of the collection run)
  full clip       an episode that starts inside the default-pose prepend (motion_time_step <= 100) and ends with
                  next_done_motion_ends; late full-clip survival = such late episodes / late episodes started there
  pass(k)         late episodes that started before phase bin k and are alive at its first step: the share that does not
                  end with bad tracking inside the bin (20 bins over the motion timeline)
  segment hazard  bad-tracking ends inside the segment / late episodes alive at its first step (started before it)
  tracking error  late rows inside the clip (motion_time_step >= 100), done rows excluded (their next_err_* values are
                  taken after the reset)
  learning curve  full-clip survival of the episodes that end in each tenth of the collection run

usage (repo root, IsaacSim python):
  python validation/results/x2_reference_rules/compare_g1_x2_datasets.py OUT_DIR
"""

from __future__ import annotations

import json
import os
import sys

import h5py
import numpy as np

PRE = 100  # default-pose prepend, steps (1 s at 50 Hz), the same for G1 and X2
OD = "offline_data"
MOTIONS = {
    "largebox": {
        "G1": f"{OD}/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
        "X2": f"{OD}/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5",
        # clip frames (motion step - 100), as in x2_largebox_reference_fix/pilot_compare.py
        "segs": {"stoop 1 (0-104)": (0, 105), "carry (105-209)": (105, 210), "stoop 2 (210-324)": (210, 325)},
    },
    "kick2": {
        "G1": f"{OD}/g1_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5",
        "X2": f"{OD}/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5",
        # the windows of x2_kick2_saturation/compare_kick2_datasets.py (motion steps 180-245 and 300-345)
        "segs": {"kick 1 (80-145)": (80, 146), "kick 2 (200-245)": (200, 246)},
    },
    "dance1": {
        "G1": f"{OD}/g1_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5",
        "X2": f"{OD}/x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5",
        "segs": {"first half (0-199)": (0, 200), "second half (200-399)": (200, 400)},
    },
}
B = 20


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


def stats(path, segs):
    with h5py.File(path, "r") as f:
        n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
        r = lambda k: np.asarray(f[k][:n]).reshape(-1)  # noqa: E731
        ep, step, gs = r("episode_id"), r("motion_time_step"), r("next_global_step")
        bad, end, tmo = r("next_done_bad_tracking") > 0, r("next_done_motion_ends") > 0, r("next_done_timeout") > 0
        done, rew = r("dones") > 0, r("rewards")
        err = {k: r(f"next_err_{k}") for k in ("body_pos_mean", "body_pos_max", "root_pos", "root_ori")}
        act = np.asarray(f["actions"][:n])
    first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
    last = np.r_[first[1:], n] - 1
    length = last - first + 1
    s0, s1 = step[first], step[last]
    fail, ok = bad[last], end[last] & ~bad[last]
    late = gs[last] >= 0.7 * gs.max()
    start = s0 <= PRE
    row_ep = np.repeat(np.arange(len(first)), length)
    T = int(step.max()) + 1

    out = {"path": path, "transitions": n, "episodes": len(first), "timeline_steps": T,
           "len_mean": float(length.mean()), "len_median": float(np.median(length)),
           "end_bad": 100 * float(fail.mean()), "end_motion": 100 * float(ok.mean()),
           "end_timeout": 100 * float(tmo[last].mean()),
           "rows_from_success_ep": 100 * float(length[ok].sum() / n),
           "rows_from_full_clip_ep": 100 * float(length[ok & start].sum() / n),
           "rows_late": 100 * float(length[late].sum() / n),
           "full_clip_all": int((ok & start).sum()),
           "late_eps": int(late.sum()), "late_success": 100 * float(ok[late].mean()),
           "late_len_mean": float(length[late].mean()),
           "late_started_before_clip": int((late & start).sum()), "late_full_clip": int((late & start & ok).sum())}
    out["late_full_clip_pct"] = 100 * out["late_full_clip"] / max(out["late_started_before_clip"], 1)

    lp = []
    for k in range(B):
        lo, hi = k * T // B, (k + 1) * T // B - 1
        enter = late & (s0 < lo) & (s1 >= lo)
        lp.append(100 * (1 - (enter & fail & (s1 <= hi)).sum() / max(enter.sum(), 1)))
    out["late_pass_bins"] = lp
    out["segs"] = {}
    for name, (a, b) in segs.items():
        lo, hi = a + PRE, b + PRE - 1
        alive = late & (s0 < lo) & (s1 >= lo)
        out["segs"][name] = 100 * float((alive & fail & (s1 <= hi)).sum() / max(alive.sum(), 1))

    curve = []
    dec = np.minimum((10 * gs[last] / max(gs.max(), 1)).astype(int), 9)
    for d in range(10):
        m = (dec == d) & start
        curve.append(100 * float(ok[m].mean()) if m.any() else float("nan"))
    out["full_clip_by_tenth"] = curve

    rows = late[row_ep] & (step >= PRE) & ~done
    out["err"] = {k: {"mean": float(v[rows].mean()), "p50": q(v[rows], 0.5), "p90": q(v[rows], 0.9)} for k, v in err.items()}
    rows_r = late[row_ep] & (step >= PRE)
    out["reward_step_late"] = float(rew[rows_r].mean())
    ret = np.add.reduceat(rew, first)
    out["return_full_clip_late"] = float(ret[late & start & ok].mean()) if (late & start & ok).any() else float("nan")
    a = np.abs(act[late[row_ep]])
    out["act_abs_mean"] = float(a.mean())
    out["act_abs_p99"] = q(a.reshape(-1)[:: max(a.size // 2_000_000, 1)], 0.99)
    out["act_over1"] = 100 * float((a > 1.0).mean())
    return out


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for motion, cfg in MOTIONS.items():
        res[motion] = {rb: stats(cfg[rb], cfg["segs"]) for rb in ("G1", "X2")}
        print(f"[done] {motion}", file=sys.stderr, flush=True)
    json.dump(res, open(f"{out_dir}/compare.json", "w"), indent=1)

    L = []
    f1 = lambda x: f"{x:.1f}"  # noqa: E731
    L.append("## 1. Teacher at the end of the run (late 30 %)\n")
    L.append("| motion | robot | late episodes | full-clip survival (full / started before the clip) | motion-end % of late episodes | mean episode length |")
    L.append("|---|---|---|---|---|---|")
    for m, d in res.items():
        for rb, s in d.items():
            L.append(f"| {m} | {rb} | {s['late_eps']:,} | {s['late_full_clip_pct']:.1f} % ({s['late_full_clip']} / {s['late_started_before_clip']}) | "
                     f"{s['late_success']:.1f} | {s['late_len_mean']:.0f} |")
    L.append("\n## 2. Where the late teacher fails\n")
    L.append("| motion | robot | " + " | ".join("segment hazard" for _ in range(3)) + " | lowest phase-bin pass % (bin) | product of the 20 bin pass rates | mean abs bin difference to G1 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m, d in res.items():
        g = np.array(d["G1"]["late_pass_bins"])
        for rb, s in d.items():
            lp = np.array(s["late_pass_bins"])
            sg = [f"{k}: {v:.1f} %" for k, v in s["segs"].items()] + [""] * 3
            L.append(f"| {m} | {rb} | {sg[0]} | {sg[1]} | {sg[2]} | {lp.min():.0f} ({int(lp.argmin())}) | {100 * np.prod(lp / 100):.1f} % | {np.abs(lp - g).mean():.1f} |")
    L.append("\nLate pass % per phase bin (20 bins over the motion timeline, prepend included):\n")
    L.append("| motion | robot | " + " | ".join(str(k) for k in range(B)) + " |")
    L.append("|---|---|" + "---|" * B)
    for m, d in res.items():
        for rb, s in d.items():
            L.append(f"| {m} | {rb} | " + " | ".join(f"{x:.0f}" for x in s["late_pass_bins"]) + " |")
    L.append("\n## 3. What the data set is made of (whole run)\n")
    L.append("| motion | robot | transitions | episodes | episode length mean / median | ends: bad tracking / motion end / timeout % | rows from motion-end episodes | rows from full-clip episodes | full-clip episodes | rows in the late 30 % |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m, d in res.items():
        for rb, s in d.items():
            L.append(f"| {m} | {rb} | {s['transitions']:,} | {s['episodes']:,} | {s['len_mean']:.0f} / {s['len_median']:.0f} | "
                     f"{s['end_bad']:.1f} / {s['end_motion']:.1f} / {s['end_timeout']:.2f} | {s['rows_from_success_ep']:.1f} % | "
                     f"{s['rows_from_full_clip_ep']:.1f} % | {s['full_clip_all']} | {s['rows_late']:.1f} % |")
    L.append("\nFull-clip survival of the episodes ending in each tenth of the run (learning curve, %):\n")
    L.append("| motion | robot | " + " | ".join(f"{10 * k}-{10 * k + 10}" for k in range(10)) + " |")
    L.append("|---|---|" + "---|" * 10)
    for m, d in res.items():
        for rb, s in d.items():
            L.append(f"| {m} | {rb} | " + " | ".join(f1(x) for x in s["full_clip_by_tenth"]) + " |")
    L.append("\n## 4. Tracking error, reward and actions (late 30 %, inside the clip)\n")
    L.append("| motion | robot | body position error mean, cm (mean / p90) | worst body, cm (p50 / p90) | root position, cm (p50 / p90) | root orientation, rad (p50 / p90) | reward per step | return of a full clip | mean abs action | p99 abs action | actions beyond 1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for m, d in res.items():
        for rb, s in d.items():
            e = s["err"]
            L.append(f"| {m} | {rb} | {100 * e['body_pos_mean']['mean']:.1f} / {100 * e['body_pos_mean']['p90']:.1f} | "
                     f"{100 * e['body_pos_max']['p50']:.1f} / {100 * e['body_pos_max']['p90']:.1f} | "
                     f"{100 * e['root_pos']['p50']:.1f} / {100 * e['root_pos']['p90']:.1f} | "
                     f"{e['root_ori']['p50']:.2f} / {e['root_ori']['p90']:.2f} | {s['reward_step_late']:.4f} | "
                     f"{s['return_full_clip_late']:.1f} | {s['act_abs_mean']:.2f} | {s['act_abs_p99']:.2f} | {s['act_over1']:.1f} % |")
    text = "\n".join(L) + "\n"
    open(f"{out_dir}/compare_tables.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
