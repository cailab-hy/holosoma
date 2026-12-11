#!/usr/bin/env python3
"""The step before the second kick of a kick2 clip, as the clip has it: feet, support, LIPM zero-moment point.

For every frame of the window: which feet are on the floor (lowest sole point < --contact and sole centre slower than
--v-slow: a foot that slides or is in the air carries nothing), the margin of the LIPM zero-moment point
c - z_c / (g + z_c'') c'' and of the static centre of mass inside the hull of the supporting soles (cm, > 0 inside), the
capture point's margin, and what each foot does (height, horizontal speed).
The acceleration is the three-point difference of the whole-body centre of mass, smoothed over --smooth frames
(Savitzky-Golay, order 3; 3 = unsmoothed).

usage (retargeting python): python check_kick2_prestep.py CLIP.npz [CLIP2.npz ...] [--frames 166 206] [--json OUT.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kick2_posture import SOLE, Robot, hull_margin  # noqa: E402

GRAV = 9.81


def analyse(path, f0, f1, contact, v_slow, smooth):
    d = np.load(path, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]
    q = np.asarray(d["joint_pos"], float)
    T, dt = len(q), 1.0 / float(np.asarray(d["fps"]).reshape(-1)[0])
    rb = Robot(names)
    F = {s: [rb.foot(q[t], s) for t in range(T)] for s in ("left", "right")}
    pts = {s: np.array([p + SOLE @ R.T for p, R in F[s]]) for s in F}
    low = {s: pts[s][:, :, 2].min(1) for s in F}
    ctr = {s: pts[s][:, -1, :2] for s in F}  # the sole's contact point (under the ankle)
    spd = {s: np.linalg.norm(np.gradient(ctr[s], dt, axis=0), axis=1) for s in F}
    yaw = {s: np.degrees(np.unwrap([np.arctan2(R[1, 0], R[0, 0]) for _, R in F[s]])) for s in F}
    tilt = {s: np.degrees(np.arccos(np.clip([R[2, 2] for _, R in F[s]], -1, 1))) for s in F}
    floor = min(np.quantile(low[s], 0.2) for s in F)
    com = np.array([rb.com(q[t]) for t in range(T)])
    if smooth > 3:
        acc = savgol_filter(com, smooth, 3, deriv=2, delta=dt, axis=0)
        vel = savgol_filter(com, smooth, 3, deriv=1, delta=dt, axis=0)
    else:
        acc = np.zeros_like(com)
        acc[1:-1] = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt ** 2
        vel = np.gradient(com, dt, axis=0)
    k = np.clip(com[:, 2] / (GRAV + savgol_filter(com[:, 2], 9, 3, deriv=2, delta=dt)), 0.03, 0.10)
    zmp = com[:, :2] - k[:, None] * acc[:, :2]
    xi = com[:, :2] + np.sqrt(com[:, 2:3] / GRAV) * vel[:, :2]
    rows = []
    for t in range(f0, f1 + 1):
        on = [s for s in F if low[s][t] - floor < contact and spd[s][t] < v_slow]
        if on:
            P = np.vstack([pts[s][t][:, :2] for s in on])
            H = P[ConvexHull(P).vertices]
            m = [100 * hull_margin(x, H) for x in (zmp[t], com[t, :2], xi[t])]
        else:
            m = [float("nan")] * 3
        rows.append(dict(frame=t, support="+".join(s[0].upper() for s in on) or "-", zmp=m[0], com=m[1], capture=m[2],
                         left_low_cm=100 * (low["left"][t] - floor), right_low_cm=100 * (low["right"][t] - floor),
                         left_speed=float(spd["left"][t]), right_speed=float(spd["right"][t]), left_tilt=float(tilt["left"][t]), right_tilt=float(tilt["right"][t]),
                         com_speed=float(np.linalg.norm(vel[t, :2])), com_acc=float(np.linalg.norm(acc[t, :2]))))
    air = [r["frame"] for r in rows if r["left_low_cm"] > 0.5]
    step = dict(frames=[air[0], air[-1]] if air else None, seconds=dt * (len(air) + 1) if air else 0.0,
                clearance_cm=max((r["left_low_cm"] for r in rows), default=0.0),
                length_cm=float(100 * np.linalg.norm(ctr["left"][f1] - ctr["left"][f0])) if rows else 0.0,
                left_path_on_floor_cm=float(100 * sum(np.linalg.norm(ctr["left"][t + 1] - ctr["left"][t]) for t in range(f0, f1) if low["left"][t] - floor < contact)),
                right_path_on_floor_cm=float(100 * sum(np.linalg.norm(ctr["right"][t + 1] - ctr["right"][t]) for t in range(f0, f1) if low["right"][t] - floor < contact)),
                right_yaw_range_deg=float(np.ptp(yaw["right"][f0:f1 + 1][low["right"][f0:f1 + 1] - floor < contact])))
    z = np.array([r["zmp"] for r in rows])
    summary = dict(step=step, zmp_margin_min_cm=float(np.nanmin(z)), zmp_margin_median_cm=float(np.nanmedian(z)), frames_zmp_outside=int(np.sum(z < 0)),
                   frames_without_support=int(np.sum(np.isnan(z))), com_speed_max=max(r["com_speed"] for r in rows), com_acc_max=max(r["com_acc"] for r in rows))
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--frames", type=int, nargs=2, default=[166, 206])
    ap.add_argument("--contact", type=float, default=0.005, help="a sole lower than this is on the floor (m)")
    ap.add_argument("--v-slow", type=float, default=0.25, help="and carries weight only if its contact point is slower than this (m/s)")
    ap.add_argument("--smooth", type=int, default=5, help="Savitzky-Golay window of the CoM acceleration (frames; 3 = plain three-point)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = {}
    for path in a.clips:
        rows, summary = analyse(path, a.frames[0], a.frames[1], a.contact, a.v_slow, a.smooth)
        out[path] = dict(summary=summary, rows=rows)
        print(path)
        print(json.dumps(summary))
        print(" frame | support | ZMP / CoM / capture point margin cm | L low cm, speed m/s, tilt | R low cm, speed m/s, tilt | CoM speed m/s, acc m/s2")
        for r in rows:
            print(f" {r['frame']:4d} | {r['support']:4s} | {r['zmp']:+6.1f} {r['com']:+6.1f} {r['capture']:+6.1f} | {r['left_low_cm']:5.1f} {r['left_speed']:5.2f} {r['left_tilt']:4.0f} | "
                  f"{r['right_low_cm']:5.1f} {r['right_speed']:5.2f} {r['right_tilt']:4.0f} | {r['com_speed']:.2f} {r['com_acc']:4.1f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
