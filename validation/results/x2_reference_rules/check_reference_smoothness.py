#!/usr/bin/env python3
"""Did an edit of a whole-body-tracking reference add kinks to the joint trajectories?

Compares AFTER.npz with BEFORE.npz (same clip, same frame count) joint by joint, on the stored joint_pos only:

  glitch     a frame that is more than --glitch deg away from the mean of its two neighbours, and more than 1.5 times
             the neighbours' own difference (one frame out of line: 15.0 -> 8.3 -> 15.0)
  reversal   the joint velocity changes sign with more than --reversal deg/frame on both sides
  acc        frame-to-frame joint acceleration (second difference x fps^2, rad/s2) against the clip's own maximum for
             that joint; "over" lists the frames above it
  vel        frame-to-frame joint velocity (rad/s)

A glitch or reversal counts as NEW when BEFORE has none at the same joint within +-2 frames.
Exit code 0 when AFTER has no new glitch and no new reversal, 1 otherwise. The acc / vel table is a report.

usage:  python check_reference_smoothness.py BEFORE.npz AFTER.npz [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def load(path):
    d = np.load(path, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    return np.asarray(d["joint_pos"])[:, 7:], names, fps


def glitches(q_deg, lim):
    mid = 0.5 * (q_deg[:-2] + q_deg[2:])
    dev = q_deg[1:-1] - mid
    span = np.abs(q_deg[2:] - q_deg[:-2])
    return [(int(t) + 1, int(j)) for t, j in np.argwhere((np.abs(dev) > lim) & (np.abs(dev) > 1.5 * span))]


def reversals(q_deg, lim):
    v = np.diff(q_deg, axis=0)
    hit = (v[:-1] * v[1:] < 0) & (np.minimum(np.abs(v[:-1]), np.abs(v[1:])) > lim)
    return [(int(t) + 1, int(j)) for t, j in np.argwhere(hit)]


def new_only(after, before, tol=2):
    return [(t, j) for t, j in after if not any(jb == j and abs(tb - t) <= tol for tb, jb in before)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--glitch", type=float, default=3.0, help="deg off the neighbours' mean")
    ap.add_argument("--reversal", type=float, default=4.0, help="deg per frame on both sides of a velocity sign change")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    qb, names, fps = load(a.before)
    qa, names_a, _ = load(a.after)
    if names != names_a or qb.shape != qa.shape:
        sys.exit("the two clips do not have the same joints / frame count")
    db, da = np.degrees(qb), np.degrees(qa)

    out = {"before": a.before, "after": a.after, "fps": fps}
    ok = True
    for label, fn, lim in (("glitch", glitches, a.glitch), ("reversal", reversals, a.reversal)):
        hb, ha = fn(db, lim), fn(da, lim)
        new = new_only(ha, hb)
        ok &= not new
        print(f"{label}: before {len(hb)}, after {len(ha)}, new {len(new)}")
        for t, j in new:
            print(f"   NEW f{t} {names[j]}: " + " ".join(f"{x:.1f}" for x in da[t - 2 : t + 3, j]) + "  (deg, f-2..f+2)")
        out[label] = {"before": [[t, names[j]] for t, j in hb], "after": [[t, names[j]] for t, j in ha],
                      "new": [[t, names[j]] for t, j in new]}

    ab, aa = np.abs(np.diff(qb, 2, axis=0)) * fps**2, np.abs(np.diff(qa, 2, axis=0)) * fps**2
    vb, va = np.abs(np.diff(qb, axis=0)) * fps, np.abs(np.diff(qa, axis=0)) * fps
    print("joint                         acc max before -> after (frame)  ratio | frames over the clip's max | vel max before -> after")
    rows = []
    for j, n in enumerate(names):
        over = (np.flatnonzero(aa[:, j] > ab[:, j].max() * 1.001) + 1).tolist()
        ratio = float(aa[:, j].max() / max(ab[:, j].max(), 1e-9))
        rows.append({"joint": n, "acc_before": float(ab[:, j].max()), "acc_after": float(aa[:, j].max()),
                     "acc_after_frame": int(aa[:, j].argmax()) + 1, "ratio": ratio, "over_frames": over,
                     "vel_before": float(vb[:, j].max()), "vel_after": float(va[:, j].max())})
        if over:
            print(f"  {n:27s} {ab[:, j].max():6.0f} -> {aa[:, j].max():6.0f} (f{aa[:, j].argmax() + 1:3d})  x{ratio:4.2f} | "
                  f"{len(over):3d}: {over[:12]}{' ...' if len(over) > 12 else ''} | {vb[:, j].max():5.2f} -> {va[:, j].max():5.2f}")
    out["joints"] = rows
    worst = max(rows, key=lambda r: r["ratio"])
    print(f"largest acc ratio: {worst['joint']} x{worst['ratio']:.2f};  largest acc after: "
          f"{max(r['acc_after'] for r in rows):.0f} rad/s2 (before {max(r['acc_before'] for r in rows):.0f})")
    print("OK: no new glitch, no new reversal" if ok else "FAIL: new glitches / reversals (see above)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
