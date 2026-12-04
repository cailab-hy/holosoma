#!/usr/bin/env python3
"""Compare kick2 episode datasets: whole-run and late (converged) pass rates per phase bin, window hazards, survivors.

  late     = episodes whose last row has next_global_step >= 0.7 * max (the last 30% of the collection run)
  pass(k)  = among late episodes that started before bin k and are alive at its start, the share that does not end
             with bad tracking inside bin k (bin = motion_time_step // 30)
  whole(k) = per-step survival product of bin k over all rows (the metric used before 2026-11-20)
  window   = bad-tracking ends in the step window / late episodes alive at its first step (started before it)
  late full-clip survival = late episodes started at step <= 100 that reach the motion end / all such episodes
"""
import sys
import h5py
import numpy as np

WINDOWS = {"kick1 slide 214-229": (214, 229), "kick1 180-245": (180, 245), "kick2 300-345": (300, 345)}


def load(path):
    with h5py.File(path, "r") as f:
        n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
        r = lambda k: np.asarray(f[k][:n]).reshape(-1)  # noqa: E731
        return r("episode_id"), r("motion_time_step"), r("next_done_bad_tracking") > 0, r("next_done_motion_ends") > 0, r("next_global_step")


def summarize(name, path):
    ep, step, bad, end, gs = load(path)
    first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]; last = np.r_[first[1:], len(ep)] - 1
    s0, s1 = step[first], step[last]; fail = bad[last]; ok = end[last] & ~bad[last]
    late = gs[last] >= 0.7 * gs.max()
    B, T = 20, int(step.max()) + 1
    b = np.minimum(step * B // T, B - 1)
    hz = np.bincount(b[bad], minlength=B) / np.maximum(np.bincount(b, minlength=B), 1)
    whole = (1 - hz) ** (T / B)
    lp = []
    for k in range(B):
        lo, hi = k * T // B, (k + 1) * T // B - 1
        enter = late & (s0 < lo) & (s1 >= lo)
        lp.append(1 - (enter & fail & (s1 <= hi)).sum() / max(enter.sum(), 1))
    win = {}
    for w, (lo, hi) in WINDOWS.items():
        alive = late & (s0 < lo) & (s1 >= lo)
        win[w] = (alive & fail & (s1 <= hi)).sum() / max(alive.sum(), 1)
    start = s0 <= 100  # started in the default-pose prepend, i.e. before the clip
    survivors_all = int((ok & start).sum()); survivors_late = int((ok & late & start).sum())
    direct = (ok & late & start).sum() / max((late & start).sum(), 1)
    return dict(name=name, eps=len(first), late=int(late.sum()), succ=100 * ok.mean(), late_succ=100 * ok[late].mean(),
                whole=whole, lp=np.array(lp), win=win, surv=(survivors_all, survivors_late), direct=direct)


def main(sets):
    rows = [summarize(n, p) for n, p in sets]
    ref = rows[0]  # the first data set is the yardstick (G1)
    print("| data | episodes (late) | success ep % (late) | full-clip survivors (start <= step 100) all / late | late full-clip survival | late pass % bins 6 / 7 / 8 / 10 / 11 | "
          + " | ".join(f"late hazard {w}" for w in WINDOWS) + " | whole-run pass % bins 6/7/8/10/11 |")
    for r in rows:
        lp, wh = 100 * r["lp"], 100 * r["whole"]
        print(f"| {r['name']} | {r['eps']:,} ({r['late']:,}) | {r['succ']:.1f} ({r['late_succ']:.1f}) | {r['surv'][0]} / {r['surv'][1]} | {100 * r['direct']:.1f}% | "
              f"{lp[6]:.0f} / {lp[7]:.0f} / {lp[8]:.0f} / {lp[10]:.0f} / {lp[11]:.0f} | "
              + " | ".join(f"{100 * r['win'][w]:.1f}%" for w in WINDOWS)
              + f" | {wh[6]:.0f}/{wh[7]:.0f}/{wh[8]:.0f}/{wh[10]:.0f}/{wh[11]:.0f} |")
    print()
    print(f"Late pass % per phase bin (0-19), and the distance to {ref['name']}: mean |difference| over the bins, "
          "and the product of the bin pass rates (an upper bound on full-clip survival: bins after a lethal one are refilled by reset episodes)")
    print("| data | " + " | ".join(str(k) for k in range(20)) + " | mean abs diff | product of pass rates |")
    for r in rows:
        lp = 100 * r["lp"]
        print(f"| {r['name']} | " + " | ".join(f"{x:.0f}" for x in lp)
              + f" | {np.abs(r['lp'] - ref['lp']).mean() * 100:.1f} | {100 * np.prod(r['lp']):.1f}% |")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([(args[i], args[i + 1]) for i in range(0, len(args), 2)])
