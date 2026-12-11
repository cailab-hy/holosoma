#!/usr/bin/env python3
"""Analyse measure_extended.py outputs of the X2 loco FastSAC policy: torques, joint limits, action smoothness, feet,
base, gait, tracking and push robustness. Writes <out-dir>/extended_stats.json and the figures fig_*.png.

Conventions (all metrics drop the first SKIP = 2 s of every rollout; cmds / sweep metrics use only envs that never
terminated; their count and the fallen count are reported per group):
  torque      tau = torque holosoma applies (after the clip), tau_pd = unclipped PD torque, per 200 Hz physics step.
              ratio = |tau| / effort_limit. "at limit" = |tau_pd| >= effort_limit (the clip is active).
              Joint types pool the left and right joint.
  limits      hard limits = robot config dof_pos_{lower,upper}_limit_list; soft = 95 % of the range (the env's
              dof_pos_limits). u = (q - lo) / (hi - lo). Distances in rad at 50 Hz control steps.
  smoothness  action rate = a_t - a_{t-1} (env action units; target = default + 0.25 a) and the PD target rate (rad per
              control step). RMS over time, per joint. HF fraction = PSD power of the PD target (and of q) above
              10 Hz / total power (de-meaned, Welch: Hann, 256 samples, 50 % overlap, 50 Hz sampling, Nyquist 25 Hz).
              tanh saturation = |action| / actor_action_scale > 0.99.
  contact     a foot (ankle_roll_link) is loaded when Fz > 20 N (THR of analyze_foot_impact.py); touchdowns use its
              definition (rise above 20 N after >= 80 ms below), on the 200 Hz force.
  slip        stance = run of >= 3 control steps whose 4 physics samples all have Fz > 20 N. Slip = horizontal
              displacement of foot_contact_point (the sole point) from the first to the last step of the stance
              ("net"), and its path length. "flat" = the same restricted to steps with foot tilt < 3 deg.
  gait        step frequency = touchdowns / s per foot; stance = time fraction loaded; double support = both loaded;
              flight = none loaded; swing clearance = max sole-point height between lift-off and the next touchdown
              above that foot's median loaded height; stride = horizontal distance between consecutive touchdown
              positions of the same foot.
  touchdown   foot orientation at the last control step before contact (and 20 ms after): toe-up angle =
              asin(x_foot . z_world) (positive: toe higher than heel), outer-edge-up = asin(y_foot . z_world) for
              the left foot and its negative for the right foot. Angles are relative to the median of the same
              foot's angle in single support (flat-foot reference). heel strike: toe-up > +3 deg, toe strike:
              < -3 deg, else flat.
  base        height = root z (plane at z = 0), roll / pitch from the root quaternion (deg).
  tracking    base velocity rotated into the base yaw frame, averaged per env over t >= 2 s, then mean / std over envs.
              ratio = achieved / commanded on each commanded axis; error = achieved - commanded.
  push        a push is counted when the env had been alive >= 2 s at the push and did not terminate at that step.
              fall = a termination in (push step, next push step] (the termination check of the push step itself
              precedes the push). survival = envs with no termination after t >= 2 s.
              recovery: v_yaw = base xy velocity in the yaw frame, smoothed with a centered 1 s (one gait cycle)
              moving average; v_ref = raw mean over the 1 s before the push. Recovered at the first time after
              which |v_smooth - v_ref| stays below thr for 1 s; thr = max(0.1 m/s, p95 of the same max deviation in
              the unpushed control group at its virtual push times). Peak deviation uses the raw velocity.
              Direction = push vector angle in the base yaw frame at the push (front = +x +- 45 deg).

usage (holosoma python, repo root):
  python validation/results/x2_loco/fast_sac_eval/analyze_extended.py \
      [--cmds extended/model_0050000_cmds.npz] [--sweep extended/model_0050000_sweep.npz]
      [--push extended/model_0050000_push_set.npz] [--push-add extended/model_0050000_push_add.npz]
      [--out-dir validation/results/x2_loco/fast_sac_eval/extended]
Missing inputs are skipped. Prints the tables, writes extended_stats.json and fig_*.png in --out-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "foot_impact"))
from analyze_foot_impact import MIN_AIR, THR, stance_end, touchdowns  # noqa: E402

SKIP = 2.0
G = 9.81
JOINT_TYPES = ["waist_yaw", "waist_pitch", "waist_roll", "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch",
               "ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch",
               "wrist_roll"]
LEG_TYPES = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
# reference palette (dataviz skill): categorical slots, ink, surface, grid
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e1e0d9"


# ------------------------------------------------------------------ helpers
def load(p):
    d = np.load(p)
    return {k: d[k] for k in d.files}


def jtype(name):
    n = name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return n


def type_index(names):
    out = {}
    for t in JOINT_TYPES:
        idx = [i for i, n in enumerate(names) if jtype(n) == t]
        if idx:
            out[t] = idx
    return out


def quat_axes(q):
    """xyzw -> body x, y, z axes in world (..., 3)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xa = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    ya = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    za = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return xa, ya, za


def yaw_of(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def roll_pitch(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def yaw_frame_vel(root):
    yaw = yaw_of(root[..., 3:7])
    vx, vy = root[..., 7], root[..., 8]
    return np.stack([np.cos(yaw) * vx + np.sin(yaw) * vy, -np.sin(yaw) * vx + np.cos(yaw) * vy], -1), yaw


def q_stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(n=0)
    return dict(n=int(v.size), median=float(np.median(v)), mean=float(v.mean()), p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)), max=float(v.max()),
                min=float(v.min()))


def groups_of(d):
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    return names, per


def valid_envs(d, g):
    names, per = groups_of(d)
    fell = d["dones"].any(0)
    envs = [e for e in range(g * per, (g + 1) * per) if not fell[e]]
    return envs, per - len(envs)


def fz_phys(d):
    fx = d["fxyz"]  # T, dec, E, 2, 3
    T, dec, E = fx.shape[:3]
    return fx[..., 2].transpose(2, 3, 0, 1).reshape(E, 2, T * dec)  # E, foot, physics step


# ------------------------------------------------------------------ A. torques
def torque_usage(d, envs, t0):
    lim = d["effort_limit"]
    tau = np.abs(d["tau"][t0:, :, envs])  # T, dec, n, J
    tpd = np.abs(d["tau_pd"][t0:, :, envs])
    names = [str(n) for n in d["dof_names"]]
    r = tau / lim
    at = tpd >= lim * (1 - 1e-6)
    per_joint = {}
    for j, n in enumerate(names):
        per_joint[n] = dict(median_ratio=float(np.median(r[..., j])), p99_ratio=float(np.percentile(r[..., j], 99)),
                            frac_at_limit=float(at[..., j].mean()), p99_abs_Nm=float(np.percentile(tau[..., j], 99)),
                            p99_demand_ratio=float(np.percentile(tpd[..., j] / lim[j], 99)), limit_Nm=float(lim[j]))
    per_type = {}
    for t, idx in type_index(names).items():
        rr, aa, dd = r[..., idx], at[..., idx], tpd[..., idx] / lim[idx]
        per_type[t] = dict(median_ratio=float(np.median(rr)), p99_ratio=float(np.percentile(rr, 99)),
                           frac_at_limit=float(aa.mean()), p99_demand_ratio=float(np.percentile(dd, 99)),
                           limit_Nm=float(lim[idx[0]]), p99_abs_Nm=float(np.percentile(tau[..., idx], 99)))
    return per_joint, per_type


# ------------------------------------------------------------------ B. joint limits
def joint_limits(d, envs, t0):
    names = [str(n) for n in d["dof_names"]]
    q = d["q"][t0:, envs]
    tg = d["target"][t0:, envs]
    lo, hi = d["pos_limit_hard"][:, 0], d["pos_limit_hard"][:, 1]
    slo, shi = d["pos_limit_soft"][:, 0], d["pos_limit_soft"][:, 1]
    out = {}
    for j, n in enumerate(names):
        qj = q[..., j]
        dist = np.minimum(qj - lo[j], hi[j] - qj)
        u = (qj - lo[j]) / (hi[j] - lo[j])
        out[n] = dict(min_dist_rad=float(dist.min()), p1_dist_rad=float(np.percentile(dist, 1)),
                      u_p0_1=float(np.percentile(u, 0.1)), u_p99_9=float(np.percentile(u, 99.9)),
                      frac_beyond_soft=float(((qj < slo[j]) | (qj > shi[j])).mean()),
                      frac_target_beyond_hard=float(((tg[..., j] < lo[j]) | (tg[..., j] > hi[j])).mean()),
                      q_min=float(qj.min()), q_max=float(qj.max()), lo=float(lo[j]), hi=float(hi[j]))
    return out


# ------------------------------------------------------------------ C. smoothness
def welch_psd(x, fs, nper=256):
    """x: (N, M) along axis 0. Returns f, mean PSD (len f, M)."""
    N = x.shape[0]
    if N < nper:
        nper = N
    step = nper // 2
    w = np.hanning(nper)
    segs = []
    for s0 in range(0, N - nper + 1, step):
        seg = x[s0 : s0 + nper]
        seg = seg - seg.mean(0)
        segs.append(np.abs(np.fft.rfft(seg * w[:, None], axis=0)) ** 2)
    P = np.mean(segs, 0) / (fs * (w**2).sum())
    return np.fft.rfftfreq(nper, 1 / fs), P


def smoothness(d, envs, t0):
    names = [str(n) for n in d["dof_names"]]
    cdt = float(d["control_dt"])
    a = d["action"][t0:, envs]
    tg = d["target"][t0:, envs]
    q = d["q"][t0:, envs]
    da = np.diff(a, axis=0)
    dtg = np.diff(tg, axis=0)
    J = len(names)
    f, Ptg = welch_psd(tg.reshape(tg.shape[0], -1), 1 / cdt)
    _, Pq = welch_psd(q.reshape(q.shape[0], -1), 1 / cdt)
    Ptg = Ptg.reshape(len(f), len(envs), J)
    Pq = Pq.reshape(len(f), len(envs), J)
    hf = f > 10.0
    pos = f > 0
    hf_tg = Ptg[hf].sum(0) / np.maximum(Ptg[pos].sum(0), 1e-20)  # envs, J
    hf_q = Pq[hf].sum(0) / np.maximum(Pq[pos].sum(0), 1e-20)
    df = f[1] - f[0]
    hf_rms_tg = np.sqrt(Ptg[hf].sum(0) * df)  # envs, J: rad RMS of the PD target above 10 Hz
    hf_rms_q = np.sqrt(Pq[hf].sum(0) * df)
    sc = d["actor_action_scale"]
    tanh_sat = (np.abs(a) / sc) > 0.99 if np.all(np.isfinite(sc)) else np.zeros_like(a, bool)
    per_joint = {}
    for j, n in enumerate(names):
        per_joint[n] = dict(action_rate_rms=float(np.sqrt((da[..., j] ** 2).mean())),
                            target_rate_rms_rad=float(np.sqrt((dtg[..., j] ** 2).mean())),
                            hf_frac_target=float(np.median(hf_tg[:, j])), hf_frac_q=float(np.median(hf_q[:, j])),
                            hf_rms_target_mrad=float(np.median(hf_rms_tg[:, j]) * 1000),
                            hf_rms_q_mrad=float(np.median(hf_rms_q[:, j]) * 1000),
                            tanh_sat_frac=float(tanh_sat[..., j].mean()))
    tot = dict(action_rate_l2_rms=float(np.sqrt((da**2).sum(-1).mean())),
               target_rate_l2_rms_rad=float(np.sqrt((dtg**2).sum(-1).mean())),
               hf_frac_target_median_all=float(np.median(hf_tg)), hf_frac_q_median_all=float(np.median(hf_q)),
               hf_rms_target_mrad_median_all=float(np.median(hf_rms_tg) * 1000),
               hf_rms_target_mrad_max_joint=float(np.median(hf_rms_tg, 0).max() * 1000),
               hf_rms_q_mrad_median_all=float(np.median(hf_rms_q) * 1000),
               tanh_sat_frac_all=float(tanh_sat.mean()))
    psd_type = {t: Ptg[:, :, idx].mean((1, 2)) for t, idx in type_index(names).items()}
    return per_joint, tot, (f, psd_type)


# ------------------------------------------------------------------ D/E/F. feet, gait, base
def feet_gait(d, envs, t0):
    fz = fz_phys(d)
    dec = d["fxyz"].shape[1]
    T = d["fxyz"].shape[0]
    dt, cdt = float(d["physics_dt"]), float(d["control_dt"])
    skip_p = t0 * dec
    cp = d["cp_pos"]
    fq = d["foot_quat"]
    xa, ya, za = quat_axes(fq)  # T, E, 2, 3
    toe_up = np.degrees(np.arcsin(np.clip(xa[..., 2], -1, 1)))
    edge = np.degrees(np.arcsin(np.clip(ya[..., 2], -1, 1)))
    edge[..., 1] *= -1  # outer edge up positive for both feet
    tilt = np.degrees(np.arccos(np.clip(za[..., 2], -1, 1)))
    root = d["root"]
    vy, yaw = yaw_frame_vel(root)
    loaded_ctrl = (d["fxyz"][..., 2] > THR).all(1)  # T, E, 2: loaded for the whole control step
    rows_td, slip_net, slip_path, slip_flat, slip_speed, clear, stride = [], [], [], [], [], [], []
    stance_f, ds_f, fl_f, tdps, bounces_l = [], [], [], [], []
    for e in envs:
        z_both = fz[e, :, skip_p:] > THR
        ds_f.append(np.mean(z_both.all(0)))
        fl_f.append(np.mean(~z_both.any(0)))
        single = loaded_ctrl[:, e].sum(-1) == 1
        for f in range(2):
            z = fz[e, f]
            stance_f.append(np.mean(z[skip_p:] > THR))
            ev, b = touchdowns(z, dt)
            bounces_l.append(b)
            ev = [i for i in ev if i >= skip_p]
            tdps.append(len(ev) / ((T * dec - skip_p) * dt))
            ref_mask = single[t0:] & loaded_ctrl[t0:, e, f]
            ref_toe = np.median(toe_up[t0:, e, f][ref_mask]) if ref_mask.any() else 0.0
            ref_edge = np.median(edge[t0:, e, f][ref_mask]) if ref_mask.any() else 0.0
            ground = np.median(cp[t0:, e, f, 2][loaded_ctrl[t0:, e, f]]) if loaded_ctrl[t0:, e, f].any() else 0.0
            prev_end = None
            prev_pos = None
            for i in ev:
                tc = i // dec - 1
                if tc < 1 or tc + 2 >= T:
                    continue
                lo_ = (prev_end // dec) if prev_end is not None else None
                if lo_ is not None and tc + 1 > lo_:
                    clear.append((cp[lo_ : tc + 1, e, f, 2].max() - ground) * 100)
                pos = cp[tc + 1, e, f, :2]
                if prev_pos is not None:
                    stride.append(np.linalg.norm(pos - prev_pos))
                prev_pos = pos
                prev_end = stance_end(z, i, dt)
                rows_td.append((toe_up[tc, e, f] - ref_toe, edge[tc, e, f] - ref_edge,
                                toe_up[tc + 1, e, f] - ref_toe, toe_up[tc, e, f], tilt[tc, e, f]))
            # slip per stance (control resolution)
            c = loaded_ctrl[t0:, e, f]
            p = cp[t0:, e, f, :2]
            tl = tilt[t0:, e, f]
            k = 0
            n = len(c)
            while k < n:
                if not c[k]:
                    k += 1
                    continue
                k2 = k
                while k2 + 1 < n and c[k2 + 1]:
                    k2 += 1
                if k2 - k + 1 >= 3:
                    seg = p[k : k2 + 1]
                    steps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
                    slip_net.append(np.linalg.norm(seg[-1] - seg[0]) * 1000)
                    slip_path.append(steps.sum() * 1000)
                    slip_speed.append(steps.sum() / ((k2 - k) * cdt))
                    flat = (tl[k : k2 + 1][1:] < 3.0) & (tl[k : k2 + 1][:-1] < 3.0)
                    slip_flat.append(steps[flat].sum() * 1000)
                k = k2 + 1
    td = np.array(rows_td) if rows_td else np.zeros((0, 5))
    rp = roll_pitch(root[t0:, envs, 3:7])
    out = dict(
        envs=len(envs),
        steps_per_s_per_foot=q_stats(tdps), stance_frac=float(np.mean(stance_f)), double_support_frac=float(np.mean(ds_f)),
        flight_frac=float(np.mean(fl_f)), bounces_per_foot_per_s=float(np.sum(bounces_l) / max(1, len(bounces_l)) /
                                                                         ((T * dec - skip_p) * dt)),
        swing_clearance_cm=q_stats(clear), stride_m=q_stats(stride),
        slip_net_mm=q_stats(slip_net), slip_path_mm=q_stats(slip_path), slip_flat_path_mm=q_stats(slip_flat),
        slip_speed_m_s=q_stats(slip_speed), n_stances=len(slip_net),
        td_toe_up_rel_deg=q_stats(td[:, 0]), td_outer_edge_up_rel_deg=q_stats(td[:, 1]),
        td_toe_up_rel_deg_20ms_after=q_stats(td[:, 2]), td_toe_up_abs_deg=q_stats(td[:, 3]), td_tilt_abs_deg=q_stats(td[:, 4]),
        td_heel_frac=float(np.mean(td[:, 0] > 3)) if len(td) else float("nan"),
        td_toe_frac=float(np.mean(td[:, 0] < -3)) if len(td) else float("nan"),
        td_flat_frac=float(np.mean(np.abs(td[:, 0]) <= 3)) if len(td) else float("nan"),
        base_height_m=q_stats(root[t0:, envs, 2]),
        base_roll_deg=dict(mean=float(np.degrees(rp[0]).mean()), std=float(np.degrees(rp[0]).std()),
                           p1=float(np.percentile(np.degrees(rp[0]), 1)), p99=float(np.percentile(np.degrees(rp[0]), 99))),
        base_pitch_deg=dict(mean=float(np.degrees(rp[1]).mean()), std=float(np.degrees(rp[1]).std()),
                            p1=float(np.percentile(np.degrees(rp[1]), 1)), p99=float(np.percentile(np.degrees(rp[1]), 99))),
        base_height_std_within_env_cm=float(np.mean(root[t0:, envs, 2].std(0)) * 100),
        ground_ref_cp_z_mm=float(np.median(cp[t0:][:, envs][..., 2][loaded_ctrl[t0:][:, envs]]) * 1000),
    )
    return out, td


def tracking(d, envs, t0, cmd):
    v, _ = yaw_frame_vel(d["root"][t0:, envs])
    wz = d["root"][t0:, envs, 12]
    m = np.concatenate([v.mean(0), wz.mean(0)[:, None]], 1)  # n, 3
    mean, std = m.mean(0), m.std(0)
    out = dict(cmd=[float(x) for x in cmd], achieved=[float(x) for x in mean], std_envs=[float(x) for x in std],
               error=[float(mean[i] - cmd[i]) for i in range(3)],
               ratio=[float(mean[i] / cmd[i]) if abs(cmd[i]) > 1e-6 else None for i in range(3)])
    return out


# ------------------------------------------------------------------ G. pushes
def movavg_centered(x, w):
    """x: (T, ...). Centered moving average over w samples; NaN where incomplete."""
    T = x.shape[0]
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x], 0), 0)
    out = np.full(x.shape, np.nan)
    h = w // 2
    for t in range(h, T - (w - h) + 1):
        out[t] = (c[t - h + w] - c[t - h]) / w
    return out


def push_analysis(d):
    names, per = groups_of(d)
    T = d["dones"].shape[0]
    cdt = float(d["control_dt"])
    dec = d["fxyz"].shape[1]
    t0 = int(round(SKIP / cdt))
    W = int(round(1.0 / cdt))
    dones = d["dones"]
    ps, pv, alive = d["push_step"], d["push_vec"], d["push_alive_steps"]
    mag = d["group_push_mag"]
    root = d["root"]
    v, yaw = yaw_frame_vel(root)
    vs = movavg_centered(v, W)
    lim = d["effort_limit"]
    names_j = [str(n) for n in d["dof_names"]]
    leg = [i for t in LEG_TYPES + ["waist_pitch", "waist_roll"] for i in type_index(names_j).get(t, [])]
    tpd = np.abs(d["tau_pd"][..., leg]) >= lim[leg] * (1 - 1e-6)  # T, dec, E, nleg
    sat_ctrl = tpd.mean((1, 3))  # T, E: fraction of leg/waist joint-substeps at limit
    fz = fz_phys(d)
    events = []
    for g, gname in enumerate(names):
        for e in range(g * per, (g + 1) * per):
            P = ps.shape[1]
            for p in range(P):
                k = int(ps[e, p])
                if k < 0:
                    continue
                nxt = [int(x) for x in ps[e, p + 1 :] if x >= 0]
                kn = nxt[0] if nxt else T - 1
                ok = alive[e, p] >= t0 and not dones[k, e]
                fall_idx = np.flatnonzero(dones[k + 1 : kn + 1, e])
                fell = ok and fall_idx.size > 0
                pre = v[max(0, k - W) : k, e].mean(0)
                dev = np.linalg.norm(vs[k : kn + 1, e] - pre, axis=-1)
                peak = np.linalg.norm(v[k + 1 : min(kn, k + W) + 1, e] - pre, axis=-1).max() if kn > k else np.nan
                vec = pv[e, p]
                ang = np.degrees(np.arctan2(*(np.array([[-np.sin(yaw[k, e]), np.cos(yaw[k, e])],
                                                         [np.cos(yaw[k, e]), np.sin(yaw[k, e])]]) @ vec)))
                rpk = roll_pitch(root[k + 1 : min(kn, k + 2 * W) + 1, e, 3:7])
                tilt_peak = float(np.degrees(np.max(np.abs(np.stack(rpk))))) if kn > k else np.nan
                ld = d["fxyz"][k, -1, e, :, 2] > THR  # loaded feet at the push (left, right)
                support = {(True, False): "L", (False, True): "R", (True, True): "both", (False, False): "none"}[
                    (bool(ld[0]), bool(ld[1]))]
                side = "left" if 45 <= ang < 135 else ("right" if -135 <= ang < -45 else None)
                lateral = None
                if side and support in ("L", "R"):
                    lateral = "toward_stance_side" if side[0].upper() == support else "toward_swing_side"
                kk = k * dec + dec
                ktd = sum(len([i for i in touchdowns(fz[e, f, kk : min(kn, k + 3 * W) * dec], float(d["physics_dt"]))[0]])
                          for f in range(2)) if not fell else np.nan
                events.append(dict(group=gname, g=g, env=e, k=k, kn=kn, ok=bool(ok), fell=bool(fell),
                                   t_fall=float((fall_idx[0] + 1) * cdt) if fell else np.nan, mag=float(mag[g]),
                                   support=support, lateral=lateral,
                                   dv=float(np.linalg.norm(d["push_post_vel"][e, p, :2] - d["push_pre_vel"][e, p, :2])),
                                   dev=dev, peak=float(peak), dir_deg=float(ang), phase=float(d["push_phase"][e, p]),
                                   tilt_peak=tilt_peak, touchdowns_3s=ktd,
                                   sat=float(np.nanmean(sat_ctrl[k + 1 : min(kn, k + W) + 1, e])) if kn > k else np.nan,
                                   dyaw=float(np.degrees(np.angle(np.exp(1j * (yaw[min(kn, k + 2 * W), e] - yaw[k, e]))))),
                                   disp=float(np.linalg.norm(root[min(kn, k + 3 * W), e, :2] - root[k, e, :2]))))
    # thresholds from the control groups (mag 0), per command family
    fam = lambda gname: gname.split("_push")[0]  # noqa: E731
    thr = {}
    for f_ in sorted({fam(n) for n in names}):
        mx = [np.nanmax(ev["dev"][: max(1, len(ev["dev"]) - W)]) for ev in events
              if fam(ev["group"]) == f_ and ev["mag"] == 0 and ev["ok"] and not ev["fell"] and len(ev["dev"]) > W]
        thr[f_] = float(max(0.1, np.nanpercentile(mx, 95))) if mx else 0.1
    for ev in events:
        th = thr[fam(ev["group"])]
        dev = ev["dev"]
        rec = np.nan
        if ev["ok"] and not ev["fell"]:
            n = len(dev)
            for t in range(0, n - W):
                seg = dev[t : t + W]
                if np.all(np.isfinite(seg)) and np.all(seg < th):
                    rec = t * cdt
                    break
        ev["recovery_s"] = rec
        ev["recovered"] = bool(np.isfinite(rec))
    # survival per env (no termination after 2 s)
    surv = ~dones[t0:].any(0)
    res = {}
    for g, gname in enumerate(names):
        evs = [ev for ev in events if ev["g"] == g and ev["ok"]]
        fallen = [ev for ev in evs if ev["fell"]]
        alive_ev = [ev for ev in evs if not ev["fell"]]
        rec = [ev["recovery_s"] for ev in alive_ev]
        r = dict(push_mag=float(mag[g]), envs=per, survival=float(surv[g * per : (g + 1) * per].mean()),
                 pushes=len(evs), falls=len(fallen), falls_per_push=len(fallen) / max(1, len(evs)),
                 dv=q_stats([ev["dv"] for ev in evs]), time_to_fall_s=q_stats([ev["t_fall"] for ev in fallen]),
                 recovery_s=q_stats(rec), recovered_frac=float(np.mean([np.isfinite(x) for x in rec])) if rec else None,
                 peak_dev_m_s=q_stats([ev["peak"] for ev in evs]), tilt_peak_deg=q_stats([ev["tilt_peak"] for ev in alive_ev]),
                 touchdowns_3s=q_stats([ev["touchdowns_3s"] for ev in alive_ev]),
                 heading_change_deg=q_stats([abs(ev["dyaw"]) for ev in alive_ev]),
                 displacement_3s_m=q_stats([ev["disp"] for ev in alive_ev]),
                 leg_waist_sat_frac_1s=float(np.nanmean([ev["sat"] for ev in evs])) if evs else None,
                 thr_m_s=thr[fam(gname)])
        if float(mag[g]) > 0 and evs:
            dirs = {}
            for nm, (a0, a1) in dict(front=(-45, 45), left=(45, 135), right=(-135, -45)).items():
                sel = [ev for ev in evs if a0 <= ev["dir_deg"] < a1]
                dirs[nm] = dict(n=len(sel), falls_per_push=float(np.mean([ev["fell"] for ev in sel])) if sel else None)
            sel = [ev for ev in evs if ev["dir_deg"] >= 135 or ev["dir_deg"] < -135]
            dirs["back"] = dict(n=len(sel), falls_per_push=float(np.mean([ev["fell"] for ev in sel])) if sel else None)
            r["by_direction"] = dirs
            ph = {}
            for b in range(4):
                lo_, hi_ = -np.pi + b * np.pi / 2, -np.pi + (b + 1) * np.pi / 2
                sel = [ev for ev in evs if lo_ <= ev["phase"] < hi_]
                ph[f"phase_bin{b}"] = dict(n=len(sel), falls_per_push=float(np.mean([ev["fell"] for ev in sel])) if sel else None)
            r["by_gait_phase"] = ph
            sup = {}
            for s_ in ("L", "R", "both", "none"):
                sel = [ev for ev in evs if ev["support"] == s_]
                sup[s_] = dict(n=len(sel), falls_per_push=float(np.mean([ev["fell"] for ev in sel])) if sel else None)
            r["by_support"] = sup
            lat = {}
            for s_ in ("toward_stance_side", "toward_swing_side"):
                sel = [ev for ev in evs if ev["lateral"] == s_]
                lat[s_] = dict(n=len(sel), falls_per_push=float(np.mean([ev["fell"] for ev in sel])) if sel else None)
            r["lateral_vs_support"] = lat
        # per joint type: % of physics steps at the effort limit in the 1 s after each counted push
        wins = [(ev["k"], ev["env"], ev["kn"]) for ev in evs if ev["kn"] > ev["k"]]
        if wins:
            at = np.concatenate([np.abs(d["tau_pd"][k + 1 : min(kn, k + W) + 1, :, e]) >= lim * (1 - 1e-6)
                                 for k, e, kn in wins], 0)  # t*, dec, J
            r["sat_1s_by_type"] = {t: float(at[..., idx].mean()) for t, idx in type_index(names_j).items()}
        res[gname] = r
    return res, events


# ------------------------------------------------------------------ figures
def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_torque(torque_cmds, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmds = list(torque_cmds)
    types = [t for t in JOINT_TYPES if t in torque_cmds[cmds[0]]["per_type"]]
    M = np.array([[torque_cmds[c]["per_type"][t]["frac_at_limit"] * 100 for c in cmds] for t in types])
    P = np.array([[torque_cmds[c]["per_type"][t]["p99_ratio"] for c in cmds] for t in types])
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6), facecolor=SURF)
    for ax, A, title, fmt, vmax in ((axs[0], M, "time at the effort limit (% of 200 Hz steps, clip active)", "{:.1f}", max(5, M.max())),
                                    (axs[1], P, "p99 of |tau| / effort limit", "{:.2f}", 1.0)):
        im = ax.imshow(A, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cmds)), cmds, rotation=30, ha="right", fontsize=8, color=INK2)
        lims = [torque_cmds[cmds[0]]["per_type"][t]["limit_Nm"] for t in types]
        ax.set_yticks(range(len(types)), [f"{t} ({l:g} Nm)" for t, l in zip(types, lims)], fontsize=8, color=INK2)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                v = A[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.55 * vmax else INK)
        ax.set_title(title, fontsize=10, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04)
        cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle("X2 FastSAC 50k, flat plane: joint torque usage per command (L/R pooled, t >= 2 s, envs that never fell)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURF)
    plt.close(fig)


def fig_tracking(track, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), facecolor=SURF)
    for ax, key, ax_i, lab, unit in ((axs[0], "vx", 0, "forward vx", "m/s"), (axs[1], "vy", 1, "lateral vy", "m/s"),
                                     (axs[2], "yaw", 2, "yaw rate wz", "rad/s")):
        style(ax)
        rows = [(r["cmd"][ax_i], r["achieved"][ax_i], r["std_envs"][ax_i]) for n, r in track.items()
                if n.startswith(key) or (key == "vx" and n.startswith("vx"))]
        if key == "vx":
            rows = [(r["cmd"][0], r["achieved"][0], r["std_envs"][0]) for n, r in track.items() if n.startswith("vx")]
        rows.sort()
        if not rows:
            continue
        c_, a_, s_ = map(np.array, zip(*rows))
        lim = max(1.05, np.abs(c_).max() * 1.05)
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--", label="achieved = commanded")
        ax.errorbar(c_, a_, yerr=s_, color=C[0], lw=2, marker="o", ms=6, capsize=3, label="achieved (mean, +-1 sd over envs)")
        if "combo(.5,.3,.5)" in track:
            r = track["combo(.5,.3,.5)"]
            ax.plot([r["cmd"][ax_i]], [r["achieved"][ax_i]], marker="D", ms=8, color=C[1], ls="none",
                    label="combined (0.5, 0.3, 0.5)")
        ax.set_xlabel(f"commanded {lab} ({unit})")
        ax.set_ylabel(f"achieved {lab} ({unit})")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{lab}", fontsize=10)
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle("Tracking sweep, flat plane, steady state (t >= 2 s, base yaw frame), 16 envs per command", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURF)
    plt.close(fig)


def fig_push(push_sets, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3), facecolor=SURF)
    for ax in axs:
        style(ax)
    k = 0
    for mode, res in push_sets.items():
        for fam, ls in (("walk_vx0.5", "-"), ("stand", "--")):
            rows = sorted((r["push_mag"], r) for n, r in res.items() if n.startswith(fam + "_push"))
            if not rows:
                continue
            m = np.array([x[0] for x in rows])
            col = C[k % len(C)]
            lab = f"{fam}, push {mode}"
            axs[0].plot(m, [x[1]["falls_per_push"] * 100 for x in rows], ls=ls, marker="o", color=col, lw=2, ms=6, label=lab)
            axs[1].plot(m, [x[1]["survival"] * 100 for x in rows], ls=ls, marker="o", color=col, lw=2, ms=6, label=lab)
            med = [x[1]["recovery_s"].get("median", np.nan) for x in rows]
            p90 = [x[1]["recovery_s"].get("p90", np.nan) for x in rows]
            axs[2].plot(m, med, ls=ls, marker="o", color=col, lw=2, ms=6, label=lab + " (median)")
            axs[2].plot(m, p90, ls=ls, marker="^", color=col, lw=1, ms=6, alpha=0.6, label=lab + " (p90)")
            k += 1
    axs[0].set_ylabel("falls per push (%)")
    axs[1].set_ylabel("envs surviving all 4 pushes (%)")
    axs[2].set_ylabel("velocity recovery time (s)")
    for ax, t in zip(axs, ("falls per push", "survival over 4 pushes (20 s)", "base-velocity recovery (non-falls)")):
        ax.set_xlabel("push magnitude (m/s)")
        ax.set_title(t, fontsize=10)
    axs[0].legend(fontsize=7, frameon=False)
    axs[2].legend(fontsize=6, frameon=False)
    fig.suptitle("Push robustness, flat plane, 32 envs per (command, magnitude), random direction, every 4 s + U(0,1) s",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURF)
    plt.close(fig)


def fig_gait(gait_cmds, td_cmds, smooth_psd, out):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), facecolor=SURF)
    for ax in axs.flat:
        style(ax)
    walk = [c for c in gait_cmds if c != "stand" and len(td_cmds.get(c, [])) > 0]
    bins = np.arange(-12, 12.5, 1)
    for i, c in enumerate(walk):
        axs[0, 0].hist(td_cmds[c][:, 0], bins=bins, histtype="step", lw=2, color=C[i % len(C)], density=True, label=c)
    axs[0, 0].axvline(3, color=MUTED, ls=":", lw=1)
    axs[0, 0].axvline(-3, color=MUTED, ls=":", lw=1)
    axs[0, 0].set_xlabel("foot toe-up angle before touchdown, rel. to flat stance (deg; + = heel strike)")
    axs[0, 0].set_ylabel("density")
    axs[0, 0].set_title("touchdown foot pitch", fontsize=10)
    axs[0, 0].legend(fontsize=7, frameon=False)
    cs = list(gait_cmds)
    x = np.arange(len(cs))
    xw = np.arange(len(walk))
    med = [gait_cmds[c]["slip_path_mm"].get("median", np.nan) for c in walk]
    p90 = [gait_cmds[c]["slip_path_mm"].get("p90", np.nan) for c in walk]
    fl = [gait_cmds[c]["slip_flat_path_mm"].get("median", np.nan) for c in walk]
    axs[0, 1].bar(xw - 0.2, med, 0.36, color=C[0], label="stance path, median")
    axs[0, 1].bar(xw + 0.2, p90, 0.36, color=C[1], label="stance path, p90")
    axs[0, 1].plot(xw, fl, "o", color=INK, ms=5, label="flat-foot part (tilt < 3 deg), median")
    axs[0, 1].set_xticks(xw, walk, rotation=30, ha="right")
    axs[0, 1].set_ylabel("sole-point horizontal travel per stance (mm)")
    axs[0, 1].set_title("foot slip per stance (Fz > 20 N), walking commands", fontsize=10)
    axs[0, 1].legend(fontsize=7, frameon=False)
    for i, key in enumerate(("base_roll_deg", "base_pitch_deg")):
        mean = [gait_cmds[c][key]["mean"] for c in cs]
        lo = [gait_cmds[c][key]["mean"] - gait_cmds[c][key]["p1"] for c in cs]
        hi = [gait_cmds[c][key]["p99"] - gait_cmds[c][key]["mean"] for c in cs]
        axs[1, 0].errorbar(x + (i - 0.5) * 0.25, mean, yerr=[lo, hi], fmt="o", color=C[i], capsize=3, lw=1.5,
                           label=key.replace("_deg", "").replace("base_", "base ") + " (mean, p1-p99)")
    axs[1, 0].axhline(0, color=MUTED, lw=0.8)
    axs[1, 0].set_xticks(x, cs, rotation=30, ha="right")
    axs[1, 0].set_ylabel("deg")
    axs[1, 0].set_title("base orientation", fontsize=10)
    axs[1, 0].legend(fontsize=7, frameon=False)
    f, psd = smooth_psd
    for i, t in enumerate(["hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll", "waist_pitch", "wrist_pitch"]):
        if t in psd:
            axs[1, 1].semilogy(f[1:], psd[t][1:], color=C[i % len(C)], lw=1.5, label=t)
    axs[1, 1].axvline(10, color=MUTED, ls=":", lw=1)
    axs[1, 1].set_xlabel("frequency (Hz)")
    axs[1, 1].set_ylabel("PSD of PD target (rad^2/Hz)")
    axs[1, 1].set_title("PD-target spectrum, cmd vx0.6 (mean over envs, L/R)", fontsize=10)
    axs[1, 1].legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle("X2 FastSAC 50k, flat plane: feet, base, action spectrum", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=120, facecolor=SURF)
    plt.close(fig)


# ------------------------------------------------------------------ main
def per_group(d, fn, *a):
    names, per = groups_of(d)
    t0 = int(round(SKIP / float(d["control_dt"])))
    out = {}
    for g, n in enumerate(names):
        envs, fell = valid_envs(d, g)
        out[n] = (envs, fell, fn(d, envs, t0, *a) if envs else None)
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ext = HERE / "extended"
    ap.add_argument("--cmds", default=str(ext / "model_0050000_cmds.npz"))
    ap.add_argument("--sweep", default=str(ext / "model_0050000_sweep.npz"))
    ap.add_argument("--push", default=str(ext / "model_0050000_push_set.npz"))
    ap.add_argument("--push-add", default=str(ext / "model_0050000_push_add.npz"))
    ap.add_argument("--out-dir", default=str(ext))
    a = ap.parse_args()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    stats = {}
    np.set_printoptions(precision=3, suppress=True)

    # ---------------- 7 commands: everything except tracking sweep / pushes
    if Path(a.cmds).exists():
        d = load(a.cmds)
        names, per = groups_of(d)
        lim = d["effort_limit"]
        dn = [str(x) for x in d["dof_names"]]
        print(f"[cmds] {a.cmds}: {len(names)} groups x {per} envs, {d['dones'].shape[0]} steps; masses "
              f"{np.nanmean(d['masses']):.1f} kg; clip(tau_pd) == tau: "
              f"{np.abs(np.clip(d['tau_pd'], -lim, lim) - d['tau']).max():.2e}; IsaacLab applied vs holosoma last "
              f"substep max |diff| {np.abs(d['tau_isaaclab'] - d['tau'][:, -1]).max():.2e} N m")
        tq = per_group(d, lambda d_, e, t0: dict(zip(("per_joint", "per_type"), torque_usage(d_, e, t0))))
        jl = per_group(d, joint_limits)
        sm = per_group(d, lambda d_, e, t0: smoothness(d_, e, t0))
        fg = per_group(d, feet_gait)
        tr = {n: tracking(d, v[0], int(round(SKIP / float(d["control_dt"]))), d["group_cmd"][g])
              for g, (n, v) in enumerate(jl.items()) if v[0]}
        torque_cmds = {n: v[2] for n, v in tq.items() if v[2]}
        walk = [n for n in names if n != "stand"]
        # all-walking pooled torque table
        envs_walk = [e for g, n in enumerate(names) if n != "stand" for e in valid_envs(d, g)[0]]
        pj_w, pt_w = torque_usage(d, envs_walk, int(round(SKIP / float(d["control_dt"]))))
        print("\n[cmds] torque usage per joint type (L/R pooled): % of 200 Hz steps at the effort limit")
        print(f"{'joint':15s} {'lim':>5s} | " + " ".join(f"{n:>7s}" for n in names) + " | walk p99|tau|/lim  p99 demand/lim")
        for t in JOINT_TYPES:
            if t not in pt_w:
                continue
            print(f"{t:15s} {pt_w[t]['limit_Nm']:5.1f} | " +
                  " ".join(f"{torque_cmds[n]['per_type'][t]['frac_at_limit'] * 100:7.2f}" for n in names) +
                  f" | {pt_w[t]['p99_ratio']:6.2f}  {pt_w[t]['p99_demand_ratio']:6.2f}")
        print("\n[cmds] joint limits (all commands pooled; joints with u outside [0.05, 0.95] or soft-limit time > 0)")
        envs_all = [e for g in range(len(names)) for e in valid_envs(d, g)[0]]
        jl_all = joint_limits(d, envs_all, int(round(SKIP / float(d["control_dt"]))))
        for n, r in jl_all.items():
            if r["u_p0_1"] < 0.05 or r["u_p99_9"] > 0.95 or r["frac_beyond_soft"] > 0:
                print(f"  {n:28s} range [{r['lo']:+.3f}, {r['hi']:+.3f}] q in [{r['q_min']:+.3f}, {r['q_max']:+.3f}] "
                      f"min dist {r['min_dist_rad']:.3f} rad; beyond soft {r['frac_beyond_soft'] * 100:.2f}%; "
                      f"target beyond hard {r['frac_target_beyond_hard'] * 100:.2f}%")
        print("\n[cmds] smoothness")
        for n in names:
            pj, tot, _ = sm[n][2]
            worst = sorted(pj.items(), key=lambda kv: -kv[1]["hf_rms_target_mrad"])[:3]
            print(f"  {n:7s} action-rate L2 RMS {tot['action_rate_l2_rms']:.3f} (target {tot['target_rate_l2_rms_rad']:.3f} "
                  f"rad/step); HF>10Hz frac target median {tot['hf_frac_target_median_all']:.4f}, q {tot['hf_frac_q_median_all']:.4f}; "
                  f"HF RMS target median {tot['hf_rms_target_mrad_median_all']:.2f} mrad, q {tot['hf_rms_q_mrad_median_all']:.2f} mrad; "
                  f"tanh sat {tot['tanh_sat_frac_all'] * 100:.2f}%; largest HF RMS: " +
                  ", ".join(f"{k} {v['hf_rms_target_mrad']:.1f} mrad ({v['hf_frac_target']:.3f})" for k, v in worst))
        print("\n[cmds] gait / feet / base")
        print(f"{'cmd':7s} {'envs':>4s} {'fell':>4s} {'st/s/ft':>7s} {'stance':>6s} {'dbl':>5s} {'flight':>6s} {'clr cm':>6s} "
              f"{'stride m':>8s} {'slip mm net/path/flat (med)':>28s} {'p90 path':>8s} {'TD toe-up med':>13s} {'heel/flat/toe %':>15s} "
              f"{'z m':>5s} {'roll':>11s} {'pitch':>11s} {'bnc/s':>5s}")
        for n in names:
            envs, fell, r = fg[n]
            if r is None:
                continue
            r = r[0]
            print(f"{n:7s} {r['envs']:4d} {fell:4d} {r['steps_per_s_per_foot'].get('median', 0):7.2f} {r['stance_frac']:6.2f} "
                  f"{r['double_support_frac']:5.2f} {r['flight_frac']:6.3f} {r['swing_clearance_cm'].get('median', np.nan):6.1f} "
                  f"{r['stride_m'].get('median', np.nan):8.2f} "
                  f"{r['slip_net_mm'].get('median', np.nan):8.1f}/{r['slip_path_mm'].get('median', np.nan):6.1f}/"
                  f"{r['slip_flat_path_mm'].get('median', np.nan):5.1f}        {r['slip_path_mm'].get('p90', np.nan):8.1f} "
                  f"{r['td_toe_up_rel_deg'].get('median', np.nan):13.1f} "
                  f"{r['td_heel_frac'] * 100:4.0f}/{r['td_flat_frac'] * 100:4.0f}/{r['td_toe_frac'] * 100:4.0f} "
                  f"{r['base_height_m']['median']:5.3f} {r['base_roll_deg']['mean']:+5.1f}+-{r['base_roll_deg']['std']:3.1f} "
                  f"{r['base_pitch_deg']['mean']:+5.1f}+-{r['base_pitch_deg']['std']:3.1f} {r['bounces_per_foot_per_s']:5.2f}")
        print("\n[cmds] tracking (yaw frame, t >= 2 s): cmd -> achieved")
        for n, r in tr.items():
            print(f"  {n:7s} cmd {r['cmd']} -> {np.round(r['achieved'], 3).tolist()} (sd envs {np.round(r['std_envs'], 3).tolist()})")
        stats["cmds"] = dict(
            file=a.cmds, fell={n: v[1] for n, v in jl.items()},
            torque={n: v[2] for n, v in tq.items()}, torque_walk_pooled=dict(per_joint=pj_w, per_type=pt_w),
            joint_limits_all=jl_all, joint_limits={n: v[2] for n, v in jl.items()},
            smoothness={n: dict(per_joint=v[2][0], total=v[2][1]) for n, v in sm.items() if v[2]},
            gait={n: v[2][0] for n, v in fg.items() if v[2]}, tracking=tr,
            checks=dict(clip_consistency_max_abs=float(np.abs(np.clip(d["tau_pd"], -lim, lim) - d["tau"]).max()),
                        isaaclab_vs_holosoma_max_abs=float(np.abs(d["tau_isaaclab"] - d["tau"][:, -1]).max()),
                        target_consistency_max_abs=float(np.abs(d["target"] - (d["default_dof_pos"] + d["action_scales"] *
                                                                               d["action_applied"])).max())))
        fig_torque(torque_cmds, od / "fig_torque_usage.png")
        fig_gait({n: v[2][0] for n, v in fg.items() if v[2]}, {n: v[2][1] for n, v in fg.items() if v[2]},
                 sm["vx0.6"][2][2] if "vx0.6" in sm else sm[names[1]][2][2], od / "fig_gait_feet_base.png")
        del d

    # ---------------- sweep: tracking + torque per command
    if Path(a.sweep).exists():
        d = load(a.sweep)
        names, per = groups_of(d)
        t0 = int(round(SKIP / float(d["control_dt"])))
        tr, tq_s, fell = {}, {}, {}
        print(f"\n[sweep] {a.sweep}: {len(names)} commands x {per} envs")
        print(f"{'cmd':16s} {'fell':>4s} {'cmd (vx,vy,wz)':>20s} {'achieved':>24s} {'ratio':>18s} {'error':>24s}")
        for g, n in enumerate(names):
            envs, f_ = valid_envs(d, g)
            fell[n] = f_
            if not envs:
                continue
            r = tracking(d, envs, t0, d["group_cmd"][g])
            tr[n] = r
            tq_s[n] = dict(zip(("per_joint", "per_type"), torque_usage(d, envs, t0)))
            rat = " ".join(f"{x:5.2f}" if x is not None else "    -" for x in r["ratio"])
            print(f"{n:16s} {f_:4d} {str(np.round(r['cmd'], 2).tolist()):>20s} {str(np.round(r['achieved'], 3).tolist()):>24s} "
                  f"{rat:>18s} {str(np.round(r['error'], 3).tolist()):>24s}")
        print("\n[sweep] % of 200 Hz steps at the effort limit, joint types with any saturation")
        types_sat = [t for t in JOINT_TYPES if any(tq_s[n]["per_type"].get(t, {}).get("frac_at_limit", 0) > 0.001 for n in tq_s)]
        print(f"{'cmd':16s} " + " ".join(f"{t[:11]:>11s}" for t in types_sat))
        for n in tq_s:
            print(f"{n:16s} " + " ".join(f"{tq_s[n]['per_type'][t]['frac_at_limit'] * 100:11.2f}" for t in types_sat))
        fg_s, jl_s = {}, {}
        print("\n[sweep] joints within 0.02 rad of a hard limit (min distance rad, % time beyond the 95 % soft limit) "
              "and gait")
        for g, n in enumerate(names):
            envs, _ = valid_envs(d, g)
            if envs:
                fg_s[n] = feet_gait(d, envs, t0)[0]
                jl_s[n] = joint_limits(d, envs, t0)
                near = [f"{k.replace('_joint', '')} {v['min_dist_rad']:+.3f} ({v['frac_beyond_soft'] * 100:.1f}%)"
                        for k, v in jl_s[n].items() if v["min_dist_rad"] < 0.02]
                r = fg_s[n]
                print(f"  {n:16s} stance {r['stance_frac']:.2f} dbl {r['double_support_frac']:.2f} clr "
                      f"{r['swing_clearance_cm'].get('median', np.nan):4.1f} cm stride {r['stride_m'].get('median', np.nan):.2f} m "
                      f"slip p90 {r['slip_path_mm'].get('p90', np.nan):4.1f} mm TD toe-up {r['td_toe_up_rel_deg'].get('median', np.nan):+5.1f} "
                      f"z {r['base_height_m']['median']:.3f} | " + ("; ".join(near) if near else "-"))
        stats["sweep"] = dict(file=a.sweep, fell=fell, tracking=tr, torque=tq_s, gait=fg_s, joint_limits=jl_s)
        fig_tracking(tr, od / "fig_tracking_sweep.png")
        del d

    # ---------------- pushes
    push_sets = {}
    for key, path in (("set", a.push), ("add", a.push_add)):
        if not Path(path).exists():
            continue
        d = load(path)
        res, events = push_analysis(d)
        push_sets[key] = res
        print(f"\n[push {key}] {path} (mode in file: {d['push_mode']})")
        print(f"{'group':20s} {'surv%':>6s} {'pushes':>6s} {'falls':>5s} {'fall/push':>9s} {'|dv| med':>8s} {'t_fall med':>10s} "
              f"{'rec med/p90 s':>13s} {'rec%':>5s} {'peak dev':>8s} {'tilt pk':>7s} {'TD 3s':>5s} {'dyaw':>5s} {'disp':>5s} "
              f"{'sat1s%':>6s} {'thr':>5s}")
        for n, r in res.items():
            rs = r["recovery_s"]
            print(f"{n:20s} {r['survival'] * 100:6.1f} {r['pushes']:6d} {r['falls']:5d} {r['falls_per_push'] * 100:8.1f}% "
                  f"{r['dv'].get('median', np.nan):8.2f} {r['time_to_fall_s'].get('median', np.nan):10.2f} "
                  f"{rs.get('median', np.nan):6.2f}/{rs.get('p90', np.nan):5.2f} "
                  f"{(r['recovered_frac'] or 0) * 100:5.0f} {r['peak_dev_m_s'].get('median', np.nan):8.2f} "
                  f"{r['tilt_peak_deg'].get('median', np.nan):7.1f} {r['touchdowns_3s'].get('median', np.nan):5.1f} "
                  f"{r['heading_change_deg'].get('median', np.nan):5.1f} {r['displacement_3s_m'].get('median', np.nan):5.2f} "
                  f"{(r['leg_waist_sat_frac_1s'] or 0) * 100:6.2f} {r['thr_m_s']:5.2f}")
            if "by_direction" in r and r["push_mag"] >= 1.5:
                print("      falls/push by direction: " + ", ".join(
                    f"{k} {v['falls_per_push'] * 100:.0f}% (n={v['n']})" for k, v in r["by_direction"].items() if v["n"]) +
                      " | by gait phase bin: " + ", ".join(
                    f"{v['falls_per_push'] * 100:.0f}%" for v in r["by_gait_phase"].values() if v["n"]))
                print("      by support at push: " + ", ".join(
                    f"{k} {v['falls_per_push'] * 100:.0f}% (n={v['n']})" for k, v in r["by_support"].items() if v["n"]) +
                      " | lateral push in single support: " + ", ".join(
                    f"{k} {v['falls_per_push'] * 100:.0f}% (n={v['n']})" for k, v in r["lateral_vs_support"].items() if v["n"]))
            if "sat_1s_by_type" in r and r["push_mag"] >= 1.0:
                print("      % at effort limit in the 1 s after the push: " + ", ".join(
                    f"{k} {v * 100:.2f}" for k, v in r["sat_1s_by_type"].items() if v > 0.0005))
        stats[f"push_{key}"] = dict(file=path, groups=res)
        del d
    if push_sets:
        fig_push(push_sets, od / "fig_push_robustness.png")

    (od / "extended_stats.json").write_text(json.dumps(jsonable(stats), indent=1))
    print("\nwrote", od / "extended_stats.json", "and figures in", od)


if __name__ == "__main__":
    main()
