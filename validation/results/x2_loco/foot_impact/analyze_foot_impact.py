#!/usr/bin/env python3
"""Touchdown impact statistics from measure_foot_impact.py output.

Per foot, the 200 Hz vertical contact force Fz (sum over the foot's collision shapes, world z) is split into contacts
(Fz > THR). A touchdown is a rise above THR after at least MIN_AIR seconds below it (a real swing). For each touchdown:
  peak60   max Fz in the first 60 ms, in body weights (BW = per-env total mass x 9.81). With rigid PhysX contact the
           touchdown impulse lands in 1-2 physics steps, so this single-sample peak scales with 1/dt and with where
           the impact falls on the 5 ms grid; it is not a physical peak force. Use the dt-robust columns below.
  peak     max Fz over the whole stance (until Fz stays below THR for MIN_AIR)
  mean20   mean Fz over the first 20 ms (BW)                     mean40  same over 40 ms
  J15      impulse sum(Fz dt) over the first 15 ms (N s)
  Jex      excess impulse of the first 15 ms above the weight-acceptance plateau (median Fz 20-60 ms after onset) (N s)
  meff     Jex / |vz_td| (kg): the mass stopped by the touchdown
  vz_td    vertical velocity of the foot contact point at the last control step before touchdown (m/s, down < 0)
  vxy_td   horizontal speed of the contact point at that step (m/s)
  apex     highest contact point height in the swing before the touchdown (cm above its stance height)
Short drops below THR inside a stance (< MIN_AIR) are counted as bounces.
Envs that fell (any done) are dropped; the first SKIP seconds are dropped.

usage: python analyze_foot_impact.py <npz> [--plot out.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THR = 20.0  # N
MIN_AIR = 0.08  # s
SKIP = 2.0  # s
G = 9.81


def touchdowns(fz, dt):
    on = fz > THR
    n = len(fz)
    air = int(round(MIN_AIR / dt))
    ev, bounces = [], 0
    i = 0
    last_off = -(10**9)  # index where the last contact ended
    in_contact = bool(on[0])
    while i < n:
        if not in_contact and on[i]:
            gap = i - last_off
            if gap >= air:
                ev.append(i)
            else:
                bounces += 1
            in_contact = True
        elif in_contact and not on[i]:
            in_contact = False
            last_off = i
        i += 1
    return ev, bounces


def stance_end(fz, i, dt):
    air = int(round(MIN_AIR / dt))
    off = np.flatnonzero(fz[i:] <= THR)
    for k in off:
        j = i + k
        if np.all(fz[j : j + air] <= THR) or j + air >= len(fz):
            return j
    return len(fz)


def analyse(path):
    d = np.load(path)
    fx = d["fxyz"]  # T, decim, E, 2, 3
    T, dec, E = fx.shape[:3]
    dt = float(d["physics_dt"])
    cdt = float(d["control_dt"])
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    bw = d["masses"] * G
    fz = fx[..., 2].transpose(2, 3, 0, 1).reshape(E, 2, T * dec)  # E, foot, time (physics steps)
    fell = d["dones"].any(0)
    cp = d["cp_pos"]  # T, E, 2, 3
    cpv = d["cp_vel"]
    root = d["root"]
    skip = int(SKIP / dt)
    res = {}
    for c, name in enumerate(names):
        envs = [e for e in range(c * per, (c + 1) * per) if not fell[e]]
        rows, bounces, stance_frac, support = [], 0, [], []
        for e in envs:
            for f in range(2):
                z = fz[e, f]
                ev, b = touchdowns(z, dt)
                bounces += b
                stance_frac.append(np.mean(z[skip:] > THR))
                ground = np.median(cp[int(SKIP / cdt) :, e, f, 2][z[skip::dec][: T - int(SKIP / cdt)] > THR]) if np.any(z[skip:] > THR) else 0.0
                prev_end = None
                for i in ev:
                    if i < skip:
                        prev_end = stance_end(z, i, dt)
                        continue
                    end = stance_end(z, i, dt)
                    w = z[i : i + int(0.06 / dt) + 1]
                    t_ctrl = i // dec - 1  # last control step whose end state precedes this physics step
                    if t_ctrl < 0:
                        continue
                    lo = (prev_end // dec) if prev_end is not None else max(0, t_ctrl - int(1.0 / cdt))
                    apex = (cp[lo : t_ctrl + 1, e, f, 2].max() - ground) * 100 if t_ctrl + 1 > lo else np.nan
                    rows.append(dict(
                        peak60=w.max() / bw[e], peak=z[i:end].max() / bw[e],
                        mean20=z[i : i + int(round(0.02 / dt))].mean() / bw[e],
                        mean40=z[i : i + int(round(0.04 / dt))].mean() / bw[e],
                        J15=z[i : i + 3].sum() * dt,
                        Jex=(z[i : i + 3] - np.median(z[i + 4 : i + 12])).sum() * dt,
                        meff=(z[i : i + 3] - np.median(z[i + 4 : i + 12])).sum() * dt / max(1e-3, abs(cpv[t_ctrl, e, f, 2])),
                        vz_td=cpv[t_ctrl, e, f, 2], vxy_td=np.linalg.norm(cpv[t_ctrl, e, f, :2]), apex=apex,
                    ))
                    prev_end = end
            tot = fz[e, :, skip:].sum(0) / bw[e]
            support.append(tot.mean())
        vel = root[int(SKIP / cdt) :, envs, 7:10]
        q = root[int(SKIP / cdt) :, envs, 3:7]  # xyzw
        # body-frame planar velocity (yaw only)
        yaw = np.arctan2(2 * (q[..., 3] * q[..., 2] + q[..., 0] * q[..., 1]), 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2))
        vx_b = np.cos(yaw) * vel[..., 0] + np.sin(yaw) * vel[..., 1]
        vy_b = -np.sin(yaw) * vel[..., 0] + np.cos(yaw) * vel[..., 1]
        wz = root[int(SKIP / cdt) :, envs, 12]
        k = {key: np.array([r[key] for r in rows]) for key in (rows[0] if rows else {})}
        dur = (T * dec - skip) * dt
        r = dict(envs=len(envs), fell=int(per - len(envs)), touchdowns=len(rows),
                 steps_per_s_per_foot=len(rows) / max(1, 2 * len(envs)) / dur,
                 bounces_per_touchdown=bounces / len(rows) if rows else float("nan"), stance_frac=float(np.mean(stance_frac)),
                 mean_support_BW=float(np.mean(support)),
                 vx=float(vx_b.mean()), vy=float(vy_b.mean()), wz=float(wz.mean()))
        for key, v in k.items():
            v = v[np.isfinite(v)]
            r[key] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                          max=float(v.max()), min=float(v.min()))
        if rows:
            r["frac_peak60_gt_1.5BW"] = float(np.mean(k["peak60"] > 1.5))
            r["frac_peak60_gt_2BW"] = float(np.mean(k["peak60"] > 2.0))
            r["frac_peak60_gt_3BW"] = float(np.mean(k["peak60"] > 3.0))
        res[name] = r
    return res, d


def table(res):
    print(f"{'cmd':7s} {'envs':>4s} {'fell':>4s} {'td/s/ft':>7s} {'vx':>5s} {'vy':>5s} {'wz':>5s} {'supBW':>5s} | "
          f"{'peak60 BW med/p90/max':>21s} | {'mean20/40 BW':>12s} | {'J15 / Jex N*s':>13s} | {'meff kg':>7s} | "
          f"{'vz_td m/s med/p10':>17s} | {'vxy_td med':>10s} | {'apex cm med':>11s} | {'>1.5/>2/>3 BW':>14s} | bounce")
    for n, r in res.items():
        if not r["touchdowns"]:
            print(f"{n:7s} {r['envs']:4d} {r['fell']:4d}  no touchdowns (stance frac {r['stance_frac']:.2f}, support {r['mean_support_BW']:.2f} BW)")
            continue
        p, v = r["peak60"], r["vz_td"]
        print(f"{n:7s} {r['envs']:4d} {r['fell']:4d} {r['steps_per_s_per_foot']:7.2f} {r['vx']:5.2f} {r['vy']:5.2f} {r['wz']:5.2f} "
              f"{r['mean_support_BW']:5.2f} | {p['median']:5.2f}/{p['p90']:5.2f}/{p['max']:5.2f}     | "
              f"{r['mean20']['median']:5.2f}/{r['mean40']['median']:5.2f}  | {r['J15']['median']:5.2f}/{r['Jex']['median']:5.2f}   | "
              f"{r['meff']['median']:7.1f} | "
              f"{v['median']:7.2f}/{v['min']:6.2f}   | {r['vxy_td']['median']:10.2f} | {r['apex']['median']:11.1f} | "
              f"{r['frac_peak60_gt_1.5BW']:4.0%}/{r['frac_peak60_gt_2BW']:4.0%}/{r['frac_peak60_gt_3BW']:4.0%} | {r['bounces_per_touchdown']:.2f}")


def plot(d, res, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fx = d["fxyz"]
    T, dec, E = fx.shape[:3]
    dt = float(d["physics_dt"])
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    bw = d["masses"] * G
    fell = d["dones"].any(0)
    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    for a, name in zip(ax[:2], ("vx0.6", "vx1.0")):
        c = names.index(name)
        e = next(e for e in range(c * per, (c + 1) * per) if not fell[e])
        z = fx[:, :, e, :, 2].reshape(T * dec, 2) / bw[e]
        t = np.arange(T * dec) * dt
        m = (t >= 6) & (t < 9)
        a.plot(t[m], z[m, 0], label="left foot")
        a.plot(t[m], z[m, 1], label="right foot")
        a.plot(t[m], z[m].sum(1), color="0.6", lw=0.8, label="sum")
        a.axhline(1, color="k", ls=":", lw=0.8)
        a.set_ylabel("Fz / body weight")
        a.set_title(f"cmd {name}: vertical foot force at 200 Hz (env {e})")
        a.legend(loc="upper right", fontsize=8)
    data = [[] for _ in names]
    # rerun the event split for the histogram
    for c, name in enumerate(names):
        for e in range(c * per, (c + 1) * per):
            if fell[e]:
                continue
            for f in range(2):
                z = fx[:, :, e, f, 2].reshape(-1)
                ev, _ = touchdowns(z, dt)
                data[c] += [z[i : i + int(0.06 / dt) + 1].max() / bw[e] for i in ev if i >= int(SKIP / dt)]
    keep = [i for i, x in enumerate(data) if x]
    ax[2].boxplot([data[i] for i in keep], tick_labels=[names[i] for i in keep], whis=(1, 99), showfliers=False)
    ax[2].axhline(1, color="k", ls=":", lw=0.8)
    ax[2].set_ylabel("single-sample touchdown peak / BW")
    ax[2].set_title("touchdown peak per command (5 ms sample; dt-dependent, see README) box: quartiles, whiskers: 1-99%")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    res, d = analyse(a.npz)
    print(f"masses: mean {np.nanmean(d['masses']):.1f} kg (min {np.nanmin(d['masses']):.1f}, max {np.nanmax(d['masses']):.1f})")
    table(res)
    Path(a.npz).with_suffix(".stats.json").write_text(json.dumps(res, indent=1))
    if a.plot:
        plot(d, res, a.plot)


if __name__ == "__main__":
    main()
