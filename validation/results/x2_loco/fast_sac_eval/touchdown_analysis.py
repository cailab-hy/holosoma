#!/usr/bin/env python3
"""Touchdown mechanics of the X2 Ultra loco policies: PPO it 2200 vs FastSAC 20k / 50k (CPU only, no simulator).

Reads the four rollouts of validation/results/x2_loco/foot_impact/ (written by measure_foot_impact.py: 7 fixed commands
x 32 envs x 1000 control steps, 200 Hz foot forces, 50 Hz foot / base states) and answers:

  Q1 touchdown speed: vz of foot_contact_point at the last pre-contact control sample (vz_td, as analyze_foot_impact.py)
     and extrapolated to the contact moment (contact inside physics step k of the next control step, dt_c = (k+0.5)
     x 5 ms after the sample): lin2 = linear in time through the last 2 samples, quad3 = quadratic through the last 3.
  Q2 approach profile (last 10 control samples), realised penalty_feet_landing_vel per touchdown, feet_phase
     counterfactuals, pelvis fall, and the realised per-second reward terms vs the training log.
  Q3 force time course aligned at onset (-20..+150 ms), plateau and rise time, the analyze script's Jex / meff,
     and dt-robust impact metrics (moving-average peaks, total-GRF excess impulse over body weight).
  Q4 strike type (heel / toe / flat / edge) from the ankle_roll_link -> foot_contact_point vector (see
     touchdown_events.py for the geometry and the pelvis-yaw approximation).
  Q5 standing at the stand command (left/right load split, contact losses, stepping).
  Q6 rough terrain (the run's own terrain mix): terrain- vs policy-driven peaks, with dt-robust metrics.

The event split is analyze_foot_impact.py's (imported through touchdown_events.py). Reward constants are those of
config_values/loco/x2/reward.py (x2_ultra_29dof_loco_fast_sac); the penalty curriculum scale is 1.0 from ~10k
iterations on (Env/penalty_scale in the run's tensorboard log), so weights are used unscaled. "Reward units" below are
what the reward manager adds per step: raw x weight x dt (dt = 0.02 s).

usage (repo root; any python with numpy + matplotlib, e.g. after `source scripts/source_isaacsim_setup.sh`):
    python validation/results/x2_loco/fast_sac_eval/touchdown_analysis.py [--out-dir DIR] [--no-plots]
Outputs in --out-dir (default: this folder): touchdown_summary.json, touchdown_report.txt and the figures
touchdown_speed.png, touchdown_approach.png, touchdown_force_profile.png, touchdown_strike.png,
touchdown_stand.png, touchdown_rough.png.
"""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from touchdown_events import (
    BAND,
    CTRL_DT,
    DEADZONE,
    F_CAP,
    F_THR,
    FORCE_W,
    FP_SIGMA,
    FP_W,
    FW0,
    LAND_W,
    PRE,
    SKIP,
    THR,
    G,
    extract_events,
    landing_cost,
    load,
    ref_height,
    tilt_fields,
    touchdowns,
)

HERE = Path(__file__).resolve().parent
FI = HERE.parent / "foot_impact"
DATASETS = [  # key, label, path, ground reference
    ("ppo2200", "PPO it 2200, plane", FI / "model_02200_foot_impact.npz", "plane"),
    ("sac20k", "FastSAC 20k, plane", FI / "fast_sac" / "model_0020000_plane.npz", "plane"),
    ("sac50k", "FastSAC 50k, plane", FI / "fast_sac" / "model_0050000_plane.npz", "plane"),
    ("sac50k_train", "FastSAC 50k, train terrain", FI / "fast_sac" / "model_0050000_train.npz", "stance"),
]
WALK = ["vx0.3", "vx0.6", "vx1.0", "vx-0.5", "vy0.5", "yaw1.0"]
# training log of the FastSAC run (Episode/* = episode sum / 20 s, i.e. reward units per second), mean of 49-50k
TRAIN_LOG_PER_S = {"alive": 9.960, "feet_phase": 4.276, "tracking_lin_vel": 1.014, "tracking_ang_vel": 1.043,
                   "penalty_action_rate": -4.994, "pose": -0.811, "penalty_feet_ori": -0.770,
                   "penalty_ang_vel_xy": -0.253, "penalty_orientation": -0.027, "penalty_close_feet_xy": -0.006,
                   "penalty_feet_landing_vel": -0.050, "penalty_feet_contact_force": -0.089}
TRAIN_LOG_RAW_PER_S = {"feet_phase": 42.76, "penalty_feet_landing_vel": 0.498, "penalty_feet_contact_force": 894.0}

# palette (dataviz reference palette, categorical slots 1-4 in fixed order) + line style as secondary encoding
COLORS = {"ppo2200": "#2a78d6", "sac20k": "#eb6834", "sac50k": "#1baf7a", "sac50k_train": "#eda100"}
STYLES = {"ppo2200": "-", "sac20k": "-", "sac50k": "-", "sac50k_train": "--"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def q(x, p):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def med(x):
    return q(x, 50)


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def stats(x):
    return {"median": r3(med(x)), "p10": r3(q(x, 10)), "p90": r3(q(x, 90)), "n": int(np.isfinite(np.asarray(x, float)).sum())}


def movavg_max(F, n, lo, hi):
    """max over window starts lo..hi-n of the n-sample moving average (F: events x samples)."""
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0))), axis=1)
    ma = (c[:, n:] - c[:, :-n]) / n  # ma[:, s] = mean F[s:s+n]
    return ma[:, lo:hi - n + 1].max(1)


# ----------------------------------------------------------------------------------------------------------------
# per-event metrics
# ----------------------------------------------------------------------------------------------------------------
def event_metrics(ev):
    dt = ev["dt"]
    j0 = PRE  # index of the last pre-contact sample in the approach arrays
    v0, v1, v2 = ev["vz_cp"][:, j0], ev["vz_cp"][:, j0 - 1], ev["vz_cp"][:, j0 - 2]
    tcn = ev["dt_c"]
    m = {}
    m["vz_td"] = v0
    m["v_lin2"] = v0 + (v0 - v1) / CTRL_DT * tcn
    # quadratic through (-2h, v2), (-h, v1), (0, v0) evaluated at t
    h = CTRL_DT
    a1 = (v0 - v1) / h
    a2 = (v0 - 2 * v1 + v2) / (2 * h * h)
    m["v_quad3"] = v0 + a1 * tcn + a2 * tcn * (tcn + h)
    m["acc_last"] = (v0 - v1) / CTRL_DT
    # lowest sole point: velocity at the last sample (cp velocity + rate of change of its offset below the cp)
    off = ev["h_low"] - ev["h_cp"]
    m["v_low_td"] = v0 + (off[:, j0] - off[:, j0 - 1]) / CTRL_DT
    m["h_cp_td"] = ev["h_cp"][:, j0]
    m["h_low_td"] = ev["h_low"][:, j0]
    m["h_cp_post"] = ev["h_cp"][:, j0 + 1]
    m["vz_post"] = ev["vz_cp"][:, j0 + 1]
    # band entry (last down-crossing of h_cp = 5 cm before contact), linear interpolation
    H, V = ev["h_cp"][:, : j0 + 1], ev["vz_cp"][:, : j0 + 1]
    above = H >= BAND
    ventry = np.full(len(H), np.nan)
    tentry = np.full(len(H), np.nan)
    for n in range(len(H)):
        idx = np.flatnonzero(above[n, :-1] & ~above[n, 1:])
        if idx.size:
            a = idx[-1]
            w = (H[n, a] - BAND) / max(1e-9, H[n, a] - H[n, a + 1])
            ventry[n] = V[n, a] + w * (V[n, a + 1] - V[n, a])
            tentry[n] = (a + w - j0) * CTRL_DT  # s, relative to the last pre-contact sample (negative)
    m["v_band_entry"] = ventry
    m["t_in_band"] = tcn - tentry
    m["acc_band"] = (m["v_lin2"] - ventry) / (tcn - tentry)
    # realised penalties per touchdown (this foot only)
    land_raw = landing_cost(ev["h_cp"], ev["vz_cp"]).sum(1)
    m["land_raw"] = land_raw
    m["land_rew"] = land_raw * LAND_W * CTRL_DT
    m["land_raw_pre"] = landing_cost(ev["h_cp"][:, : j0 + 1], ev["vz_cp"][:, : j0 + 1]).sum(1)
    m["n_band_samples"] = ((ev["h_cp"][:, : j0 + 1] < BAND) & (ev["h_cp"][:, : j0 + 1] > -0.002)).sum(1)
    force_raw = np.clip(ev["fmax"][:, j0 + 1:] - F_THR, 0, F_CAP).sum(1)
    m["force_raw"] = force_raw
    m["force_rew"] = force_raw * FORCE_W * CTRL_DT
    # gait phase at touchdown
    x = (ev["phi"][:, j0] + np.pi) / (2 * np.pi)
    m["x_td"] = x
    m["ref_td"] = ref_height(ev["phi"][:, j0])
    m["ref_oth_td"] = ref_height(ev["phi_oth"][:, j0])
    m["pel_vz_td"] = ev["pel_vz"][:, j0]
    m["v_rel_td"] = v0 - ev["pel_vz"][:, j0]
    m["grf_pre20"] = ev["Ftot"][:, :FW0].mean(1)  # total GRF in the 20 ms before onset (BW)
    # forces (F: physics samples, index FW0 = onset)
    F, Ft = ev["F"], ev["Ftot"]
    a = FW0
    m["peak60"] = F[:, a:a + 13].max(1)
    m["mean10"] = F[:, a:a + 2].mean(1)
    m["mean20"] = F[:, a:a + 4].mean(1)
    m["mean40"] = F[:, a:a + 8].mean(1)
    plateau = np.median(F[:, a + 4:a + 12], axis=1)
    jex = (F[:, a:a + 3].sum(1) - 3 * plateau) * ev["bw"] * dt
    m["Jex"] = jex
    m["meff"] = jex / np.maximum(1e-3, np.abs(v0))
    m["F10max"] = movavg_max(F, 2, a, a + 16)  # 10 ms moving-average peak within 0-80 ms
    m["F20max"] = movavg_max(F, 4, a, a + 16)  # 20 ms
    m["Ftot20max"] = movavg_max(Ft, 4, a, a + 16)
    m["J10ex"] = (Ft[:, a:a + 2] - 1).sum(1) * ev["bw"] * dt  # total GRF impulse above body weight, N s
    m["J20ex"] = (Ft[:, a:a + 4] - 1).sum(1) * ev["bw"] * dt
    m["dV40"] = (Ft[:, a:a + 8] - 1).sum(1) * G * dt  # vertical momentum change / mass over 0-40 ms, m/s
    m["t_peak10"] = (np.argmax((F[:, a:a + 15] + F[:, a + 1:a + 16]) / 2, axis=1)) * dt  # s after onset
    m["fh_ratio"] = (ev["Fh"][:, a:a + 13] / np.maximum(F[:, a:a + 13], 0.05)).max(1)
    # strike type at the last pre-contact sample (sole geometry, mm)
    dht = ev["dht"][:, j0] * 1000
    dml = ev["dml_lat"][:, j0] * 1000
    m["dht_td"] = dht
    m["dml_td"] = dml
    m["pitch_td_deg"] = np.degrees(np.arcsin(np.clip(dht / 188.0, -1, 1)))
    m["roll_td_deg"] = np.degrees(np.arcsin(np.clip(dml / 90.0, -1, 1)))
    cls = np.full(len(dht), "flat", dtype=object)
    edge = (np.abs(dml) > 5) & (np.abs(dml) > np.abs(dht))
    cls[edge & (dml > 0)] = "lateral"
    cls[edge & (dml < 0)] = "medial"
    cls[~edge & (dht > 5)] = "toe"
    cls[~edge & (dht < -5)] = "heel"
    m["strike"] = cls
    flat1 = (np.abs(ev["dht"][:, j0 + 1]) * 1000 < 2) & (np.abs(ev["dml_lat"][:, j0 + 1]) * 1000 < 2)
    m["flat_at_post"] = flat1
    # validation of the geometry: kinematic time to contact of the lowest point vs force-based contact time
    m["dt_kin_low"] = ev["h_low"][:, j0] / np.maximum(1e-3, -m["v_low_td"])
    m["dt_kin_cp"] = ev["h_cp"][:, j0] / np.maximum(1e-3, -v0)
    return m


# ----------------------------------------------------------------------------------------------------------------
# Q2: feet_phase counterfactuals
# ----------------------------------------------------------------------------------------------------------------
def feet_phase_step(h, r, h_o, r_o):
    return np.exp(-((h - r) ** 2 + (h_o - r_o) ** 2) / FP_SIGMA)


def counterfactuals(ev, v_c):
    """Per-touchdown reward change (reward units, weight x dt) of two softer landings at sole speed v_c.

    A 'same contact time': the foot follows min(actual height, line of slope v_c ending at the contact height at the
      actual contact time), so it has to be lower earlier; samples on the line descend at v_c.
    B 'decelerate in the band, land later': the actual trajectory until it enters the 5 cm band, then constant v_c;
      contact is delayed. Only the swing foot's own feet_phase and landing terms are re-evaluated; the other foot,
      the phase clock and all other terms are left as they were (B is therefore an optimistic bound).
    """
    j0 = PRE
    n = len(ev["i"])
    t = (np.arange(ev["h_cp"].shape[1]) - j0) * CTRL_DT
    tc = ev["dt_c"]
    H, V = ev["h_cp"], ev["vz_cp"]
    r = ref_height(ev["phi"])
    r_o = ref_height(ev["phi_oth"])
    Ho = ev["h_oth"]
    pre = np.arange(H.shape[1]) <= j0
    h_anchor = np.clip(H[:, j0] + V[:, j0] * tc, 0, None)  # cp height at the contact moment (edge strikes: > 0)
    line = h_anchor[:, None] + v_c * (tc[:, None] - t[None, :])
    useA = pre[None, :] & (line < H)
    HA = np.where(useA, line, H)
    VA = np.where(useA, -v_c, V)
    fp0 = FP_W * CTRL_DT * feet_phase_step(H, r, Ho, r_o)
    fpA = FP_W * CTRL_DT * feet_phase_step(HA, r, Ho, r_o)
    l0 = LAND_W * CTRL_DT * landing_cost(H, V)
    lA = LAND_W * CTRL_DT * landing_cost(HA, VA)
    out = {"A_dfeet_phase": (fpA - fp0)[:, pre].sum(1), "A_dlanding": (lA - l0)[:, pre].sum(1)}
    # B: from band entry descend at v_c; extra samples until the new contact are evaluated with the phase clock
    # continuing (phi advances 2 pi x 0.02 per step at the 1 s gait period)
    dB_fp, dB_l, delay = np.zeros(n), np.zeros(n), np.zeros(n)
    dphi = 2 * np.pi * CTRL_DT
    for e in range(n):
        idx = np.flatnonzero((H[e, : j0 + 1] >= BAND))
        if not idx.size:
            continue
        a = idx[-1]  # last sample above the band
        t_entry = t[a] + (H[e, a] - BAND) / max(1e-6, -V[e, a]) if V[e, a] < 0 else t[a]
        t_new = t_entry + (BAND - h_anchor[e]) / v_c
        delay[e] = t_new - tc[e]
        # samples from a+1 to the new contact; actual samples from a+1 to j0 (+ the post samples are stance in both)
        js = np.arange(a + 1, j0 + 1 + int(np.ceil(max(0.0, delay[e]) / CTRL_DT)))
        tt = (js - j0) * CTRL_DT
        hB = np.clip(BAND - v_c * (tt - t_entry), h_anchor[e], None)
        phiB = ev["phi"][e, a] + (js - a) * dphi
        phiBo = ev["phi_oth"][e, a] + (js - a) * dphi
        hoB = np.where(js < H.shape[1], Ho[e, np.minimum(js, H.shape[1] - 1)], Ho[e, -1])
        fpB = FP_W * CTRL_DT * feet_phase_step(hB, ref_height(phiB), hoB, ref_height(phiBo)).sum()
        lB = LAND_W * CTRL_DT * landing_cost(hB, np.full_like(hB, -v_c)).sum()
        # actual over the same samples: the actual foot is on the ground (h=0) after contact
        ja = js[js < H.shape[1]]
        hA = H[e, ja]
        fpA_ = FP_W * CTRL_DT * feet_phase_step(hA, r[e, ja], Ho[e, ja], r_o[e, ja]).sum()
        lA_ = LAND_W * CTRL_DT * landing_cost(hA, V[e, ja]).sum()
        dB_fp[e] = fpB - fpA_
        dB_l[e] = lB - lA_
    out.update({"B_dfeet_phase": dB_fp, "B_dlanding": dB_l, "B_delay": delay})
    return out


# ----------------------------------------------------------------------------------------------------------------
# realised per-second reward terms over the whole rollout (plane only: the reward's ray-cast height = world z)
# ----------------------------------------------------------------------------------------------------------------
def realised_terms(d):
    fx = d["fxyz"]
    T = fx.shape[0]
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    fell = d["dones"].any(0)
    t0 = int(SKIP / CTRL_DT)
    h = d["cp_pos"][t0:, :, :, 2].astype(np.float64)
    vz = d["cp_vel"][t0:, :, :, 2].astype(np.float64)
    r = ref_height(d["phase"][t0:])
    fp = np.exp(-((h - r) ** 2).sum(-1) / FP_SIGMA)  # T', E
    land = landing_cost(h, vz).sum(-1)
    fmax = np.linalg.norm(fx[t0:], axis=-1).max(1)  # T', E, 2
    force = np.clip(fmax - F_THR, 0, F_CAP).sum(-1)
    out = {}
    for c, nme in enumerate(names):
        es = [e for e in range(c * per, (c + 1) * per) if not fell[e]]
        out[nme] = {  # per second, raw and in reward units
            "feet_phase_raw_per_s": r3(fp[:, es].mean() / CTRL_DT),
            "feet_phase_rew_per_s": r3(fp[:, es].mean() * FP_W),
            "landing_raw_per_s": r3(land[:, es].mean() / CTRL_DT),
            "landing_rew_per_s": r3(land[:, es].mean() * LAND_W),
            "force_raw_per_s": r3(force[:, es].mean() / CTRL_DT),
            "force_rew_per_s": r3(force[:, es].mean() * FORCE_W),
        }
    del T
    return out


# ----------------------------------------------------------------------------------------------------------------
# Q3: ensemble force profile
# ----------------------------------------------------------------------------------------------------------------
def ensemble(F, dt):
    mean = F.mean(0)
    a = FW0
    t = (np.arange(F.shape[1]) - a) * dt
    win = slice(a + 8, F.shape[1])  # 40..150 ms
    ip = a + 8 + int(np.argmax(mean[win]))
    P = mean[ip]
    k = ip
    while k > a and mean[k - 1] >= 0.9 * P:
        k -= 1
    return {"mean": mean, "t": t, "plateau": float(P), "t_plateau_ms": float(t[ip] * 1000), "t90_ms": float(t[k] * 1000),
            "max_0_15ms": float(mean[a:a + 4].max()), "dip_15_40ms": float(mean[a + 3:a + 9].min())}


# ----------------------------------------------------------------------------------------------------------------
# Q5: standing
# ----------------------------------------------------------------------------------------------------------------
def standing(d):
    fx = d["fxyz"]
    T, dec, E = fx.shape[:3]
    dt = float(d["physics_dt"])
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    c = names.index("stand")
    fell = d["dones"].any(0)
    es = [e for e in range(c * per, (c + 1) * per) if not fell[e]]
    bw = d["masses"] * G
    fz = fx[..., 2].transpose(2, 3, 0, 1).reshape(E, 2, T * dec)
    cp = d["cp_pos"]
    skip = int(SKIP / dt)
    air = int(round(0.08 / dt))
    share_t, light, events = [], [], []
    drift = []
    for e in es:
        z = fz[e]
        tot = z.sum(0)
        share = z[0] / np.maximum(tot, 1e-6)
        share_t.append(share)
        light.append(z[:, skip:].min(0) / bw[e])  # load of the lighter foot over time
        for f in range(2):
            on = z[f] > THR
            # runs below THR
            dz = np.diff(np.r_[1, on.astype(int), 1])
            starts = np.flatnonzero(dz == -1)
            ends = np.flatnonzero(dz == 1)
            for s, en in zip(starts, ends):
                if s == 0:
                    continue
                dur = en - s
                ts, te = s // dec, min(T - 1, en // dec)
                lift = (cp[ts:te + 1, e, f, 2].max() - cp[max(0, ts - 1), e, f, 2]) * 1000
                dxy = np.linalg.norm(cp[min(T - 1, te + 1), e, f, :2] - cp[max(0, ts - 1), e, f, :2]) * 1000
                events.append(dict(env=e, foot=f, t=s * dt, dur_ms=dur * dt * 1000, kind="bounce" if dur < air else "step",
                                   lift_mm=float(lift), dxy_mm=float(dxy), load_before=float(z[f, max(0, s - 4):s].mean() / bw[e]),
                                   other_before=float(z[1 - f, max(0, s - 4):s].mean() / bw[e])))
        p0 = cp[int(SKIP / float(d["control_dt"])), e, :, :2]
        p1 = cp[-1, e, :, :2]
        drift.append(np.linalg.norm(p1 - p0, axis=-1).max() * 1000)
    share_t = np.array(share_t)  # envs x time
    light = np.array(light)
    sh = share_t[:, skip:]
    ev_after = [x for x in events if x["t"] >= SKIP]
    ev_before = [x for x in events if x["t"] < SKIP]
    res = {
        "envs": len(es),
        "share_left_mean": r3(sh.mean()),
        "share_left_env_mean": stats(sh.mean(1)),
        "abs_share_minus_half_env_mean": stats(np.abs(sh.mean(1) - 0.5)),
        "share_left_time_std_env_median": r3(med(sh.std(1))),
        "lighter_foot_load_BW": stats(light.ravel()),
        "frac_time_lighter_below_50N": r3(float(np.mean(np.array([light[n] * bw[e] < 50 for n, e in enumerate(es)])))),
        "frac_time_lighter_below_20N": r3(float(np.mean(np.array([light[n] * bw[e] < 20 for n, e in enumerate(es)])))),
        "contact_losses_total": len(events),
        "losses_before_2s": {"bounce": sum(x["kind"] == "bounce" for x in ev_before), "step": sum(x["kind"] == "step" for x in ev_before)},
        "losses_after_2s": {"bounce": sum(x["kind"] == "bounce" for x in ev_after), "step": sum(x["kind"] == "step" for x in ev_after)},
        "envs_with_loss_after_2s": len({x["env"] for x in ev_after}),
        "after_2s_lift_mm": stats([x["lift_mm"] for x in ev_after]) if ev_after else None,
        "after_2s_dxy_mm": stats([x["dxy_mm"] for x in ev_after]) if ev_after else None,
        "after_2s_dur_ms": stats([x["dur_ms"] for x in ev_after]) if ev_after else None,
        "after_2s_load_before_BW": stats([x["load_before"] for x in ev_after]) if ev_after else None,
        "before_2s_lift_mm": stats([x["lift_mm"] for x in ev_before]) if ev_before else None,
        "before_2s_t_s": stats([x["t"] for x in ev_before]) if ev_before else None,
        "foot_drift_2_20s_mm": stats(drift),
        "events_after_2s": ev_after[:40],
    }
    return res, share_t, light, es


# ----------------------------------------------------------------------------------------------------------------
# Q6: rough terrain
# ----------------------------------------------------------------------------------------------------------------
DG_BINS_MM = [-1000, -20, -8, -2, 2, 8, 20, 1000]
V_BINS = [0.0, 0.5, 0.6, 0.7, 0.8, 2.0]


def rough(ev, m, evp, mp, root0):
    """Terrain- vs policy-driven peaks on the train terrain (ev/m) against the plane run of the same checkpoint (evp/mp).

    dground = stance height of the landing foot minus that of the other (stance) foot at touchdown (< 0: step down).
    h_contact = height of the lowest sole point above its own later stance level at the contact moment (plane ~0;
    > 0: the sole first touched something higher than where it finally rests, i.e. a bump or an edge).
    """
    walk, walkp = ev["cmd"] > 0, evp["cmd"] > 0
    hi, hip = m["peak60"] > 3.0, mp["peak60"] > 3.0
    dg = ev["dground"] * 1000
    j0 = PRE
    h_contact = (ev["h_low"][:, j0] + m["v_low_td"] * ev["dt_c"]) * 1000
    h_contact_p = (evp["h_low"][:, j0] + mp["v_low_td"] * evp["dt_c"]) * 1000
    stance_tilt = np.hypot(ev["dht"][:, j0 + 3], ev["dml_lat"][:, j0 + 3]) * 1000
    t_pk = np.argmax(ev["F"][:, FW0:FW0 + 13], axis=1) * ev["dt"] * 1000
    t_pk_p = np.argmax(evp["F"][:, FW0:FW0 + 13], axis=1) * evp["dt"] * 1000
    a = FW0
    conc = ev["F"][:, a:a + 4].max(1) / np.maximum(ev["F"][:, a:a + 4].sum(1), 1e-6)
    conc_p = evp["F"][:, a:a + 4].max(1) / np.maximum(evp["F"][:, a:a + 4].sum(1), 1e-6)
    env_hi, cnt = np.unique(ev["env"][walk & hi], return_counts=True)
    cnt = np.sort(cnt)[::-1]
    out = {
        "start_xy_spread_m": r3(float(np.ptp(root0[:, :2], axis=0).max())),
        "walk_touchdowns": int(walk.sum()), "walk_touchdowns_plane": int(walkp.sum()),
        "frac_peak60_gt_3BW": r3(float(np.mean(hi[walk]))), "frac_peak60_gt_3BW_plane": r3(float(np.mean(hip[walkp]))),
        "F20max": stats(m["F20max"][walk]), "F20max_plane": stats(mp["F20max"][walkp]),
        "F10max": stats(m["F10max"][walk]), "F10max_plane": stats(mp["F10max"][walkp]),
        "J20ex": stats(m["J20ex"][walk]), "J20ex_plane": stats(mp["J20ex"][walkp]),
        "frac_F20max_gt_1.5BW": r3(float(np.mean(m["F20max"][walk] > 1.5))),
        "frac_F20max_gt_1.5BW_plane": r3(float(np.mean(mp["F20max"][walkp] > 1.5))),
        "v_lin2": stats(m["v_lin2"][walk]), "v_lin2_plane": stats(mp["v_lin2"][walkp]),
        "dground_mm": stats(dg[walk]), "abs_dground_mm": stats(np.abs(dg[walk])),
        "h_contact_mm": stats(h_contact[walk]), "h_contact_mm_plane": stats(h_contact_p[walkp]),
        "stance_tilt_mm": stats(stance_tilt[walk]),
        "gt3BW_vs_rest": {
            "dground_mm": [stats(dg[walk & hi]), stats(dg[walk & ~hi])],
            "v_lin2": [stats(m["v_lin2"][walk & hi]), stats(m["v_lin2"][walk & ~hi])],
            "pelvis_vz_td": [stats(m["pel_vz_td"][walk & hi]), stats(m["pel_vz_td"][walk & ~hi])],
            "h_contact_mm": [stats(h_contact[walk & hi]), stats(h_contact[walk & ~hi])],
            "stance_tilt_mm": [stats(stance_tilt[walk & hi]), stats(stance_tilt[walk & ~hi])],
            "F20max": [stats(m["F20max"][walk & hi]), stats(m["F20max"][walk & ~hi])],
            "J20ex": [stats(m["J20ex"][walk & hi]), stats(m["J20ex"][walk & ~hi])],
            "max_sample_share_of_first_20ms_impulse": [stats(conc[walk & hi]), stats(conc[walk & ~hi])],
            "max_sample_share_plane_all": stats(conc_p[walkp]),
            "frac_peak_after_15ms": [r3(float(np.mean(t_pk[walk & hi] > 15))), r3(float(np.mean(t_pk_p[walkp & hip] > 15)))
                                     if (walkp & hip).any() else None],
            "_order": "[>3BW, rest] (frac_peak_after_15ms: [train >3BW, plane >3BW])",
        },
        "envs_with_gt3BW": int(len(env_hi)), "envs_walking": int(len(np.unique(ev["env"][walk]))),
        "top10_envs_share_of_gt3BW": r3(float(cnt[:10].sum() / max(1, cnt.sum()))),
        "corr": {"peak60_vs_speed": r3(float(np.corrcoef(m["peak60"][walk], -m["v_lin2"][walk])[0, 1])),
                 "peak60_vs_speed_plane": r3(float(np.corrcoef(mp["peak60"][walkp], -mp["v_lin2"][walkp])[0, 1])),
                 "F20max_vs_speed": r3(float(np.corrcoef(m["F20max"][walk], -m["v_lin2"][walk])[0, 1])),
                 "speed_vs_dground (|v| up when stepping down)": r3(float(np.corrcoef(-m["v_lin2"][walk], -dg[walk])[0, 1])),
                 "peak60_vs_dground": r3(float(np.corrcoef(m["peak60"][walk], dg[walk])[0, 1])),
                 "F20max_vs_dground": r3(float(np.corrcoef(m["F20max"][walk], dg[walk])[0, 1]))},
        "by_dground_mm": {}, "speed_matched": {},
    }
    for lo, hi_ in zip(DG_BINS_MM[:-1], DG_BINS_MM[1:]):
        s = walk & (dg >= lo) & (dg < hi_)
        out["by_dground_mm"][f"[{lo},{hi_})"] = {"n": int(s.sum()), "rate_gt3BW": r3(float(np.mean(hi[s]))),
                                                 "v_lin2_median": r3(med(m["v_lin2"][s])), "F20max_median": r3(med(m["F20max"][s])),
                                                 "F20max_p90": r3(q(m["F20max"][s], 90))}
    for lo, hi_ in zip(V_BINS[:-1], V_BINS[1:]):
        s = walk & (-m["v_lin2"] >= lo) & (-m["v_lin2"] < hi_)
        sp = walkp & (-mp["v_lin2"] >= lo) & (-mp["v_lin2"] < hi_)
        out["speed_matched"][f"|v_c| [{lo},{hi_})"] = {
            "train": {"n": int(s.sum()), "rate_gt3BW": r3(float(np.mean(hi[s]))), "F20max_median": r3(med(m["F20max"][s])),
                      "F10max_median": r3(med(m["F10max"][s]))},
            "plane": {"n": int(sp.sum()), "rate_gt3BW": r3(float(np.mean(hip[sp]))) if sp.any() else None,
                      "F20max_median": r3(med(mp["F20max"][sp])), "F10max_median": r3(med(mp["F10max"][sp]))}}
    extra = {"t_pk": t_pk, "t_pk_p": t_pk_p, "h_contact": h_contact}
    return out, extra


# ----------------------------------------------------------------------------------------------------------------
def summarise(all_ev, all_m, all_cf, realised, stand):
    S = {}
    for key, label, _, _ in DATASETS:
        ev, m = all_ev[key], all_m[key]
        names = ev["names"]
        S[key] = {"label": label, "commands": {}}
        for cn in WALK:
            s = ev["cmd"] == names.index(cn)
            if not s.any():
                continue
            ens = ensemble(ev["F"][s], ev["dt"])
            cls, cnt = np.unique(m["strike"][s], return_counts=True)
            row = {
                "touchdowns": int(s.sum()),
                # Q1
                "vz_td": stats(m["vz_td"][s]), "v_contact_lin2": stats(m["v_lin2"][s]), "v_contact_quad3": stats(m["v_quad3"][s]),
                "v_lowest_point_td": stats(m["v_low_td"][s]), "dt_contact_ms": stats(ev["dt_c"][s] * 1000),
                "frac_abs_v_contact_le_0.4": r3(float(np.mean(np.abs(m["v_lin2"][s]) <= 0.4))),
                "frac_abs_v_contact_le_0.35": r3(float(np.mean(np.abs(m["v_lin2"][s]) <= 0.35))),
                "h_cp_td_mm": stats(m["h_cp_td"][s] * 1000), "h_low_td_mm": stats(m["h_low_td"][s] * 1000),
                "h_cp_first_post_sample_mm": stats(m["h_cp_post"][s] * 1000), "vz_first_post_sample": stats(m["vz_post"][s]),
                # Q2
                "approach_h_cp_mm_median_j-9..+2": [r3(x * 1000) for x in np.median(ev["h_cp"][s, PRE - 9:PRE + 3], axis=0)],
                "approach_vz_median_j-9..+2": [r3(x) for x in np.median(ev["vz_cp"][s, PRE - 9:PRE + 3], axis=0)],
                "approach_h_low_mm_median_j-9..+2": [r3(x * 1000) for x in np.median(ev["h_low"][s, PRE - 9:PRE + 3], axis=0)],
                "v_band_entry": stats(m["v_band_entry"][s]), "t_in_band_ms": stats(m["t_in_band"][s] * 1000),
                "acc_in_band": stats(m["acc_band"][s]), "acc_last_interval": stats(m["acc_last"][s]),
                "band_samples_pre_contact": stats(m["n_band_samples"][s]),
                "landing_raw_per_td": stats(m["land_raw"][s]), "landing_rew_per_td": stats(m["land_rew"][s]),
                "landing_rew_per_td_mean": r3(float(np.mean(m["land_rew"][s]))),
                "force_raw_per_td": stats(m["force_raw"][s]), "force_rew_per_td_mean": r3(float(np.mean(m["force_rew"][s]))),
                "x_td": stats(m["x_td"][s]), "ref_height_td_mm": stats(m["ref_td"][s] * 1000),
                "ref_height_other_foot_td_mm": stats(m["ref_oth_td"][s] * 1000),
                "pelvis_vz_td": stats(m["pel_vz_td"][s]), "sole_vz_rel_pelvis_td": stats(m["v_rel_td"][s]),
                "total_grf_20ms_before_BW": stats(m["grf_pre20"][s]),
                # Q3
                "ens_plateau_BW": r3(ens["plateau"]), "ens_t_plateau_ms": r3(ens["t_plateau_ms"]), "ens_t90_ms": r3(ens["t90_ms"]),
                "ens_max_0_15ms_BW": r3(ens["max_0_15ms"]), "ens_dip_15_40ms_BW": r3(ens["dip_15_40ms"]),
                "ens_mean_profile_BW_-20..150ms_5ms": [r3(x) for x in ens["mean"]],
                "peak60": stats(m["peak60"][s]), "mean10": stats(m["mean10"][s]), "mean20": stats(m["mean20"][s]),
                "mean40": stats(m["mean40"][s]), "Jex": stats(m["Jex"][s]), "frac_Jex_negative": r3(float(np.mean(m["Jex"][s] < 0))),
                "meff": stats(m["meff"][s]), "F10max": stats(m["F10max"][s]), "F20max": stats(m["F20max"][s]),
                "Ftot20max": stats(m["Ftot20max"][s]), "J10ex": stats(m["J10ex"][s]), "J20ex": stats(m["J20ex"][s]),
                "dV40": stats(m["dV40"][s]), "t_peak10_ms": stats(m["t_peak10"][s] * 1000),
                "frac_peak60_gt_3BW": r3(float(np.mean(m["peak60"][s] > 3))),
                # Q4
                "strike_fraction": {str(k): r3(v / s.sum()) for k, v in zip(cls, cnt)},
                "dht_td_mm (z_heel - z_toe)": stats(m["dht_td"][s]), "pitch_td_deg (+ toe down)": stats(m["pitch_td_deg"][s]),
                "lateral_lower_td_mm": stats(m["dml_td"][s]), "frac_flat_at_first_post_sample": r3(float(np.mean(m["flat_at_post"][s]))),
                "corr_dt_contact_vs_kin_lowest_point": r3(float(np.corrcoef(ev["dt_c"][s], m["dt_kin_low"][s])[0, 1])),
                "corr_dt_contact_vs_kin_cp": r3(float(np.corrcoef(ev["dt_c"][s], m["dt_kin_cp"][s])[0, 1])),
            }
            if key in all_cf:
                for vc, cf in all_cf[key].items():
                    row[f"cf_v{vc}"] = {k: stats(v[s]) | {"mean": r3(float(np.mean(v[s])))} for k, v in cf.items()}
            # strike-conditional force metrics
            row["by_strike"] = {}
            for k in np.unique(m["strike"][s]):
                ss = s & (m["strike"] == k)
                if ss.sum() >= 20:
                    row["by_strike"][str(k)] = {"n": int(ss.sum()), "mean20": r3(med(m["mean20"][ss])), "F20max": r3(med(m["F20max"][ss])),
                                                "Jex": r3(med(m["Jex"][ss])), "t_peak10_ms": r3(med(m["t_peak10"][ss] * 1000)),
                                                "v_lin2": r3(med(m["v_lin2"][ss])), "vz_first_post": r3(med(m["vz_post"][ss]))}
            S[key]["commands"][cn] = row
        if key in realised:
            S[key]["realised_per_second"] = realised[key]
        S[key]["stand"] = stand[key]
    return S


# ----------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------
def _style(plt):
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2})


def plots(all_ev, all_m, stand_raw, rough_extra, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    keys = [k for k, *_ in DATASETS]
    labels = {k: lab for k, lab, *_ in DATASETS}

    # Q1: touchdown speed per command (median, p10-p90 whiskers)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    w = 0.2
    for a, (mk, title) in zip(ax, (("vz_td", "last pre-contact sample (vz_td)"), ("v_lin2", "extrapolated to the contact moment"))):
        for n, k in enumerate(keys):
            ev, m = all_ev[k], all_m[k]
            meds, lo, hi = [], [], []
            for cn in WALK:
                s = ev["cmd"] == ev["names"].index(cn)
                x = -m[mk][s]
                meds.append(med(x)); lo.append(q(x, 10)); hi.append(q(x, 90))
            xs = np.arange(len(WALK)) + (n - 1.5) * w
            meds, lo, hi = map(np.array, (meds, lo, hi))
            a.bar(xs, meds, w * 0.9, color=COLORS[k], label=labels[k], hatch="//" if k == "sac50k_train" else None,
                  edgecolor=SURF, linewidth=0)
            a.errorbar(xs, meds, yerr=[meds - lo, hi - meds], fmt="none", ecolor=INK2, elinewidth=1, capsize=0)
        a.axhspan(0.35, 0.40, color=GRID, zorder=0)
        a.text(len(WALK) - 0.5, 0.375, "target 0.35-0.4", ha="right", va="center", fontsize=8, color=INK2)
        a.set_xticks(range(len(WALK)), WALK)
        a.set_title(f"downward sole speed, {title}")
        a.set_ylim(0, 1.25)
    ax[0].set_ylabel("|vz| of foot_contact_point (m/s), median, whiskers p10-p90")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_speed.png", dpi=120)
    plt.close(fig)

    # Q2: approach profile (median over touchdowns), per command
    fig, ax = plt.subplots(2, len(WALK), figsize=(16, 6.4), sharex=True, sharey="row")
    js = np.arange(-9, 3)
    for c, cn in enumerate(WALK):
        for k in keys:
            ev = all_ev[k]
            s = ev["cmd"] == ev["names"].index(cn)
            hh = np.median(ev["h_cp"][s, PRE - 9:PRE + 3], 0) * 1000
            vv = np.median(ev["vz_cp"][s, PRE - 9:PRE + 3], 0)
            ax[0, c].plot(js, hh, STYLES[k], color=COLORS[k], marker="o", ms=3, label=labels[k])
            ax[1, c].plot(js, vv, STYLES[k], color=COLORS[k], marker="o", ms=3)
        ax[0, c].axhspan(0, BAND * 1000, color=GRID, zorder=0)
        ax[0, c].set_title(cn)
        ax[1, c].axhline(-DEADZONE, color=INK2, lw=0.8, ls=":")
        ax[1, c].axvline(0.5, color=INK2, lw=0.8, ls=":")
        ax[0, c].axvline(0.5, color=INK2, lw=0.8, ls=":")
        ax[1, c].set_xticks(range(-9, 3, 3))
    fig.supxlabel("control sample (20 ms apart; 0 = last sample before contact, dotted line = contact)")
    ax[0, 0].set_ylabel("sole height h (mm), median\nshaded: 5 cm penalty band")
    ax[1, 0].set_ylabel("sole vz (m/s), median\ndotted: 0.2 m/s deadzone")
    ax[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("approach of the sole (foot_contact_point) over the last 10 control steps "
                 "(train terrain: height above the stance level of the lowest sole point)")
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_approach.png", dpi=120)
    plt.close(fig)

    # Q3: ensemble force
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for c, cn in enumerate(WALK):
        a = ax.flat[c]
        for k in keys:
            ev = all_ev[k]
            s = ev["cmd"] == ev["names"].index(cn)
            ens = ensemble(ev["F"][s], ev["dt"])
            a.plot(ens["t"] * 1000, ens["mean"], STYLES[k], color=COLORS[k], label=labels[k], drawstyle="steps-post")
        a.axhline(1, color=INK2, lw=0.8, ls=":")
        a.axvline(0, color=INK2, lw=0.8, ls=":")
        a.set_title(cn)
    for a in ax[1]:
        a.set_xlabel("time from onset (ms; 200 Hz samples)")
    for a in ax[:, 0]:
        a.set_ylabel("landing-foot Fz / body weight (ensemble mean)")
    ax.flat[0].legend(fontsize=8)
    fig.suptitle("vertical force on the landing foot aligned at the 20 N onset")
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_force_profile.png", dpi=120)
    plt.close(fig)

    # Q4: strike geometry
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    bins = np.linspace(-12, 12, 49)
    for k in ("ppo2200", "sac50k"):
        ev, m = all_ev[k], all_m[k]
        for cn, ls in (("vx1.0", "-"), ("vx-0.5", "--"), ("vy0.5", ":")):
            s = ev["cmd"] == ev["names"].index(cn)
            ax[0].hist(m["pitch_td_deg"][s], bins, histtype="step", color=COLORS[k], ls=ls, lw=1.6, label=f"{labels[k].split(',')[0]} {cn}")
    ax[0].axvspan(-np.degrees(np.arcsin(5 / 188)), np.degrees(np.arcsin(5 / 188)), color=GRID, zorder=0)
    ax[0].set_xlabel("sole pitch at the last pre-contact sample (deg, + toe down)\nshaded: 'flat' (heel-toe height difference < 5 mm)")
    ax[0].set_ylabel("touchdowns")
    ax[0].legend(fontsize=7)
    # validation: kinematic time-to-contact of the lowest sole point vs the force-based contact time
    ev, m = all_ev["sac50k"], all_m["sac50k"]
    walk = ev["cmd"] > 0
    for kk in range(4):
        s = walk & (ev["k"] == kk)
        ax[1].boxplot([m["dt_kin_low"][s] * 1000], positions=[kk * 5 + 2.5], widths=1.5, showfliers=False)
        ax[1].boxplot([m["dt_kin_cp"][s] * 1000], positions=[kk * 5 + 4.0], widths=1.0, showfliers=False,
                      boxprops=dict(color=INK2, ls="--"), medianprops=dict(color=COLORS["sac20k"]))
    ax[1].plot([0, 20], [0, 20], color=INK2, lw=0.8, ls=":")
    ax[1].set_xticks([2.5, 7.5, 12.5, 17.5], ["2.5", "7.5", "12.5", "17.5"])
    ax[1].set_xlabel("contact time after the last sample from the force onset substep (ms)")
    ax[1].set_ylabel("height / speed at the last sample (ms)")
    ax[1].set_title("FastSAC 50k: lowest sole point (solid) vs contact point (dashed)")
    # force by strike type, FastSAC 50k, all walking commands
    for cls, col in (("flat", COLORS["ppo2200"]), ("heel", COLORS["sac20k"]), ("toe", COLORS["sac50k"])):
        s = walk & (m["strike"] == cls)
        if s.sum() < 20:
            continue
        ens = ensemble(ev["F"][s], ev["dt"])
        ax[2].plot(ens["t"] * 1000, ens["mean"], color=col, drawstyle="steps-post", label=f"{cls} strike (n={s.sum()})")
    s = (all_ev["ppo2200"]["cmd"] > 0)
    ens = ensemble(all_ev["ppo2200"]["F"][s], all_ev["ppo2200"]["dt"])
    ax[2].plot(ens["t"] * 1000, ens["mean"], color=INK2, ls="--", lw=1.2, drawstyle="steps-post", label="PPO 2200, all")
    ax[2].axhline(1, color=INK2, lw=0.8, ls=":")
    ax[2].set_xlabel("time from onset (ms)")
    ax[2].set_ylabel("landing-foot Fz / BW (ensemble mean)")
    ax[2].set_title("FastSAC 50k plane, force by strike type")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_strike.png", dpi=120)
    plt.close(fig)

    # Q5: standing
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.5))
    for col, k in enumerate(("sac20k", "sac50k")):
        share_t, light, es, dt = stand_raw[k]
        t = np.arange(share_t.shape[1]) * dt
        a = ax[0, col]
        for n in range(min(6, len(es))):
            a.plot(t, share_t[n], lw=0.8, color=[COLORS["ppo2200"], COLORS["sac20k"], COLORS["sac50k"], COLORS["sac50k_train"], "#e87ba4", "#008300"][n],
                   label=f"env {es[n]}")
        a.plot(t, share_t.mean(0), color=INK, lw=2, label="mean of all stand envs")
        a.axhline(0.5, color=INK2, lw=0.8, ls=":")
        a.axvline(SKIP, color=INK2, lw=0.8, ls=":")
        a.set_ylim(0, 1)
        a.set_title(f"{labels[k]}: stand command, left-foot share of the vertical load")
        a.set_xlabel("time (s); dotted: 2 s analysis start")
        a.set_ylabel("Fz_left / (Fz_left + Fz_right)")
        a.legend(fontsize=7, ncol=2, loc="lower right")
        b = ax[1, col]
        b.hist(light.ravel(), bins=np.linspace(0, 0.6, 61), color=COLORS[k])
        b.axvline(THR / (44.0 * G), color=INK2, lw=0.8, ls=":")
        b.set_xlabel("load of the lighter foot / BW (200 Hz samples after 2 s); dotted: 20 N")
        b.set_ylabel("samples")
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_stand.png", dpi=120)
    plt.close(fig)

    # Q6: rough terrain
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    evp, mp = all_ev["sac50k"], all_m["sac50k"]
    evt, mt = all_ev["sac50k_train"], all_m["sac50k_train"]
    wp, wt = evp["cmd"] > 0, evt["cmd"] > 0
    dg = evt["dground"] * 1000
    rates, vcs, ns = [], [], []
    for lo, hi in zip(DG_BINS_MM[:-1], DG_BINS_MM[1:]):
        s = wt & (dg >= lo) & (dg < hi)
        rates.append(np.mean(mt["peak60"][s] > 3)); vcs.append(-med(mt["v_lin2"][s])); ns.append(int(s.sum()))
    xs = np.arange(len(rates))
    ax[0].bar(xs, rates, 0.6, color=COLORS["sac50k_train"])
    for x, r, n, v in zip(xs, rates, ns, vcs):
        ax[0].text(x, r + 0.004, f"|v|={v:.2f}\nn={n}", ha="center", fontsize=7, color=INK2)
    ax[0].axhline(np.mean(mp["peak60"][wp] > 3), color=COLORS["sac50k"], lw=1.5, ls="--")
    ax[0].text(-0.4, np.mean(mp["peak60"][wp] > 3) + 0.003, "plane", fontsize=7, color=INK2)
    lab = ["<-20", "-20..-8", "-8..-2", "-2..2", "2..8", "8..20", ">20"]
    ax[0].set_xticks(xs, lab)
    ax[0].set_ylim(0, max(rates) * 1.35)
    ax[0].set_xlabel("ground step at touchdown (mm, landing foot minus stance foot; < 0 step down)")
    ax[0].set_ylabel("fraction of touchdowns with peak60 > 3 BW")
    ax[0].set_title("train terrain: >3 BW sample peaks vs step height\n(median contact speed annotated)")
    # speed-matched: dt-robust peak (ax[1]) and single-sample >3 BW rate (ax[2]), one measure per axis
    cx = 0.5 * (np.array(V_BINS[:-1]) + np.minimum(np.array(V_BINS[1:]), 0.9))
    for k, ev_, m_, w_ in (("sac50k", evp, mp, wp), ("sac50k_train", evt, mt, wt)):
        f20, rt = [], []
        for lo, hi in zip(V_BINS[:-1], V_BINS[1:]):
            s = w_ & (-m_["v_lin2"] >= lo) & (-m_["v_lin2"] < hi)
            f20.append(med(m_["F20max"][s]) if s.sum() >= 20 else np.nan)
            rt.append(np.mean(m_["peak60"][s] > 3) if s.sum() >= 20 else np.nan)
        ax[1].plot(cx, f20, STYLES[k], color=COLORS[k], marker="o", ms=5, label=labels[k])
        ax[2].plot(cx, rt, STYLES[k], color=COLORS[k], marker="o", ms=5, label=labels[k])
    for a_ in (ax[1], ax[2]):
        a_.set_xticks(cx, [f"{lo}-{hi}" if hi < 2 else f">{lo}" for lo, hi in zip(V_BINS[:-1], V_BINS[1:])])
        a_.set_xlabel("extrapolated contact speed |v_c| bin (m/s)")
        a_.legend(fontsize=7)
    ax[1].set_ylabel("F20max median (BW)")
    ax[1].set_title("speed-matched: 20 ms moving-average peak of the landing foot")
    ax[2].set_ylabel("fraction with peak60 > 3 BW")
    ax[2].set_title("speed-matched: single-sample (5 ms) peaks above 3 BW")
    tb = np.arange(0, 70, 5)
    h_t = np.histogram(rough_extra["t_pk"][wt & (mt["peak60"] > 3)], bins=tb - 2.5)[0]
    h_p = np.histogram(rough_extra["t_pk_p"][wp & (mp["peak60"] > 3)], bins=tb - 2.5)[0]
    ax[3].bar(tb[:-1] - 1.2, h_t / max(1, h_t.sum()), 2.2, color=COLORS["sac50k_train"], label=f"train terrain (n={h_t.sum()})")
    ax[3].bar(tb[:-1] + 1.2, h_p / max(1, h_p.sum()), 2.2, color=COLORS["sac50k"], label=f"plane (n={h_p.sum()})")
    ax[3].set_xlabel("time of the single-sample peak after onset (ms)")
    ax[3].set_ylabel("fraction of the > 3 BW touchdowns")
    ax[3].set_title("FastSAC 50k: when the > 3 BW sample occurs")
    ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "touchdown_rough.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
def report(S):
    S = {k: v for k, v in S.items() if k != "meta"}
    print("=== Q1 touchdown speed (m/s, median; extrapolated = lin2 at dt_c=(k+0.5)*5ms; quad3 in brackets) ===")
    print(f"{'data':14s} {'cmd':7s} {'n':>5s} {'vz_td':>6s} {'v_c lin2':>9s} {'[quad3]':>8s} {'v_low':>6s} {'|v_c|<=0.4':>10s} {'h_cp td mm':>10s} {'h_low td':>8s} {'h_cp +1':>7s} {'vz +1':>6s}")
    for k, s in S.items():
        for cn, r in s["commands"].items():
            print(f"{k:14s} {cn:7s} {r['touchdowns']:5d} {r['vz_td']['median']:6.2f} {r['v_contact_lin2']['median']:9.2f} "
                  f"[{r['v_contact_quad3']['median']:6.2f}] {r['v_lowest_point_td']['median']:6.2f} {r['frac_abs_v_contact_le_0.4']:10.2f} "
                  f"{r['h_cp_td_mm']['median']:10.1f} {r['h_low_td_mm']['median']:8.1f} {r['h_cp_first_post_sample_mm']['median']:7.1f} {r['vz_first_post_sample']['median']:6.2f}")
    print("\n=== Q2 band / penalty (per touchdown, this foot; reward units = raw x weight x 0.02) ===")
    print(f"{'data':14s} {'cmd':7s} {'v_entry':>7s} {'t_band ms':>9s} {'acc_band':>8s} {'acc_last':>8s} {'land raw':>8s} {'land rew':>8s} {'force rew':>9s} {'x_td':>5s} {'ref mm':>6s} {'refO mm':>7s} {'pel vz':>6s} {'rel vz':>6s} {'GRF-20ms':>8s}")
    for k, s in S.items():
        for cn, r in s["commands"].items():
            print(f"{k:14s} {cn:7s} {r['v_band_entry']['median']:7.2f} {r['t_in_band_ms']['median']:9.0f} {r['acc_in_band']['median']:8.2f} "
                  f"{r['acc_last_interval']['median']:8.2f} {r['landing_raw_per_td']['median']:8.3f} {r['landing_rew_per_td_mean']:8.4f} "
                  f"{r['force_rew_per_td_mean']:9.4f} {r['x_td']['median']:5.2f} {r['ref_height_td_mm']['median']:6.1f} "
                  f"{r['ref_height_other_foot_td_mm']['median']:7.1f} {r['pelvis_vz_td']['median']:6.2f} {r['sole_vz_rel_pelvis_td']['median']:6.2f} "
                  f"{r['total_grf_20ms_before_BW']['median']:8.2f}")
    print("\n  counterfactuals (mean per touchdown, reward units): A = same contact time, lower earlier; B = slow down in band, land later")
    for k, s in S.items():
        for cn, r in s["commands"].items():
            parts = []
            for vc in ("0.35", "0.2"):
                cf = r.get(f"cf_v{vc}")
                if cf:
                    parts.append(f"v{vc}: A dFP {cf['A_dfeet_phase']['mean']:+.3f} dLand {cf['A_dlanding']['mean']:+.3f} | "
                                 f"B dFP {cf['B_dfeet_phase']['mean']:+.3f} dLand {cf['B_dlanding']['mean']:+.3f} delay {cf['B_delay']['median']*1000:.0f}ms")
            if parts:
                print(f"  {k:14s} {cn:7s} " + "  ||  ".join(parts))
    print("\n  realised per second over the rollout (reward units; training log 49-50k: feet_phase +4.28, landing -0.050, force -0.089)")
    for k, s in S.items():
        if "realised_per_second" in s:
            for cn, r in s["realised_per_second"].items():
                print(f"  {k:14s} {cn:7s} feet_phase {r['feet_phase_rew_per_s']:+.3f}  landing {r['landing_rew_per_s']:+.4f}  force {r['force_rew_per_s']:+.4f}")
    print("\n=== Q3 force after onset (BW unless noted; medians) ===")
    print(f"{'data':14s} {'cmd':7s} {'ens0-15':>7s} {'dip':>5s} {'plat':>5s} {'t_pl':>5s} {'t90':>5s} | {'m10':>5s} {'m20':>5s} {'m40':>5s} {'pk60':>5s} {'>3BW':>5s} | {'Jex':>6s} {'Jex<0':>5s} {'meff':>6s} | {'F10max':>6s} {'F20max':>6s} {'Ftot20':>6s} {'J10ex':>6s} {'J20ex':>6s} {'dV40':>6s} {'tpk10':>5s}")
    for k, s in S.items():
        for cn, r in s["commands"].items():
            print(f"{k:14s} {cn:7s} {r['ens_max_0_15ms_BW']:7.2f} {r['ens_dip_15_40ms_BW']:5.2f} {r['ens_plateau_BW']:5.2f} {r['ens_t_plateau_ms']:5.0f} {r['ens_t90_ms']:5.0f} | "
                  f"{r['mean10']['median']:5.2f} {r['mean20']['median']:5.2f} {r['mean40']['median']:5.2f} {r['peak60']['median']:5.2f} {r['frac_peak60_gt_3BW']:5.3f} | "
                  f"{r['Jex']['median']:6.2f} {r['frac_Jex_negative']:5.2f} {r['meff']['median']:6.1f} | {r['F10max']['median']:6.2f} {r['F20max']['median']:6.2f} "
                  f"{r['Ftot20max']['median']:6.2f} {r['J10ex']['median']:6.2f} {r['J20ex']['median']:6.2f} {r['dV40']['median']:6.3f} {r['t_peak10_ms']['median']:5.0f}")
    print("\n=== Q4 strike type at the last pre-contact sample (flat: |z_heel - z_toe| and |z_lat - z_med| <= 5 mm) ===")
    for k, s in S.items():
        for cn, r in s["commands"].items():
            fr = " ".join(f"{a}={b:.2f}" for a, b in sorted(r["strike_fraction"].items()))
            bs = " | ".join(f"{a}: n={b['n']} m20={b['mean20']:.2f} F20={b['F20max']:.2f} tpk={b['t_peak10_ms']:.0f}ms vz+1={b['vz_first_post']:.2f}"
                            for a, b in r["by_strike"].items())
            print(f"{k:14s} {cn:7s} pitch {r['pitch_td_deg (+ toe down)']['median']:+5.1f} deg  lat-lower {r['lateral_lower_td_mm']['median']:+4.1f} mm  "
                  f"{fr}  flat@+1 {r['frac_flat_at_first_post_sample']:.2f}  corr(dt_c, kin low/cp) "
                  f"{r['corr_dt_contact_vs_kin_lowest_point']:.2f}/{r['corr_dt_contact_vs_kin_cp']:.2f}\n{'':23s}{bs}")
    print("\n=== Q5 stand ===")
    for k, s in S.items():
        st = s["stand"]
        print(f"{k:14s} {json.dumps({x: y for x, y in st.items() if x != 'events_after_2s'})}")
        for e in st["events_after_2s"][:12]:
            print(f"{'':16s}{e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ev, all_m, all_cf, realised, stand, stand_raw = {}, {}, {}, {}, {}, {}
    for key, label, path, ground in DATASETS:
        d = load(path)
        ev = extract_events(d, ground=ground)
        all_ev[key] = ev
        all_m[key] = event_metrics(ev)
        if ground == "plane":
            all_cf[key] = {"0.35": counterfactuals(ev, 0.35), "0.2": counterfactuals(ev, 0.2)}
            realised[key] = realised_terms(d)
        st, share_t, light, es = standing(d)
        stand[key] = st
        stand_raw[key] = (share_t, light, es, float(d["physics_dt"]))
        print(f"loaded {key}: {len(ev['i'])} touchdowns", flush=True)
    S = summarise(all_ev, all_m, all_cf, realised, stand)
    root0 = load(DATASETS[3][2])["root"][0]
    rough_res, rough_extra = rough(all_ev["sac50k_train"], all_m["sac50k_train"], all_ev["sac50k"], all_m["sac50k"], root0)
    S["sac50k_train"]["rough"] = rough_res
    # plane reference for Q6
    mp, evp = all_m["sac50k"], all_ev["sac50k"]
    wp = evp["cmd"] > 0
    S["sac50k"]["walk_all"] = {"frac_peak60_gt_3BW": r3(float(np.mean(mp["peak60"][wp] > 3))), "F20max": stats(mp["F20max"][wp]),
                               "F10max": stats(mp["F10max"][wp]), "J20ex": stats(mp["J20ex"][wp]), "peak60": stats(mp["peak60"][wp]),
                               "corr_peak60_vs_speed": r3(float(np.corrcoef(mp["peak60"][wp], -mp["v_lin2"][wp])[0, 1]))}
    for k in all_ev:
        w = all_ev[k]["cmd"] > 0
        m = all_m[k]
        S[k]["walk_all_strike_fraction"] = {str(c): r3(float(np.mean(m["strike"][w] == c))) for c in np.unique(m["strike"][w])}
    S["meta"] = {"train_log_per_s_49_50k": TRAIN_LOG_PER_S, "train_log_raw_per_s_49_50k": TRAIN_LOG_RAW_PER_S,
                 "reward_units": "raw x weight x dt(0.02); penalty curriculum scale 1.0",
                 "files": {k: str(p) for k, _, p, _ in DATASETS}}
    (out_dir / "touchdown_summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(S)
        print("\n=== Q6 rough terrain (FastSAC 50k, train) ===")
        print(json.dumps(rough_res, indent=1))
        print("plane reference:", json.dumps(S["sac50k"]["walk_all"]))
    txt = buf.getvalue()
    print(txt)
    (out_dir / "touchdown_report.txt").write_text(txt)
    if not a.no_plots:
        plots(all_ev, all_m, stand_raw, rough_extra, out_dir)
        print("figures written to", out_dir)


if __name__ == "__main__":
    main()
