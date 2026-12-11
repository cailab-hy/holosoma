"""Unclipped commanded PD torque on waist pitch / roll in an X2 FastSAC episode dataset.

tau = s_p*kp*(a - q_rel) - s_d*kd*qd  (action scale 1, target = default(+bias) + a; q_rel = q - default(+bias), so
the per-env default-pose bias cancels). kp 40, kd 5, s_p, s_d ~ U[0.9, 1.1] per episode (not stored).
tau0 uses the state at the policy step (= first of the 4 PD substeps exactly, up to s_p/s_d);
tau1 uses the next stored state with the same action (= proxy for the state after the 4th substep).
critic_observations layout (sorted terms): actions[0:29] base_ang_vel[29:32] base_lin_vel[32:35] dof_pos[35:64]
dof_vel[64:93] motion_command joint_pos[93:122] joint_vel[122:151].
"""
import json
import sys

import h5py
import numpy as np

path, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
KP, KD, E24, E48 = 40.0, 5.0, 24.0, 48.0
J = {"waist_pitch": 13, "waist_roll": 14}
LIM = {"waist_pitch": 0.314, "waist_roll": 0.488}
PRE = 100  # default-pose prepend (verified by layout_check.py)

with h5py.File(path, "r") as f:
    n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
    ep = f["episode_id"][:n]
    mts = f["motion_time_step"][:n]
    gs = f["next_global_step"][:n]
    bad = f["next_done_bad_tracking"][:n] > 0
    end = f["next_done_motion_ends"][:n] > 0
    R = {k: {x: np.zeros(n, np.float32) for x in ("q", "qd", "a", "ref", "tau0", "tau1", "up", "lo", "tp", "td")} for k in J}
    for s in range(0, n, 250_000):
        e = min(n, s + 250_000)
        co = f["critic_observations"][s:e, 35:122]
        nco = f["next_critic_observations"][s:e, 35:93]
        act = f["actions"][s:e]
        for k, j in J.items():
            q, qd, a = co[:, j], co[:, 29 + j], act[:, j]
            ref = co[:, 58 + j]
            qn, qdn = nco[:, j], nco[:, 29 + j]
            tp, td = KP * (a - q), -KD * qd
            t0 = tp + td
            t1 = KP * (a - qn) - KD * qdn
            corners = np.stack([sp * tp + sd * td for sp in (0.9, 1.1) for sd in (0.9, 1.1)], 1)
            up = np.abs(corners).max(1)
            same_sign = (np.sign(corners) == np.sign(corners[:, :1])).all(1)
            lo = np.where(same_sign, np.abs(corners).min(1), 0.0)
            for x, v in (("q", q), ("qd", qd), ("a", a), ("ref", ref), ("tau0", t0), ("tau1", t1), ("up", up), ("lo", lo), ("tp", tp), ("td", td)):
                R[k][x][s:e] = v
        print(f"  {tag}: {e}/{n}", flush=True)

first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
last = np.r_[first[1:], n] - 1
ep_len = last - first + 1
row_ep = np.repeat(np.arange(len(first)), ep_len)
succ_ep = end[last] & ~bad[last]
succ = succ_ep[row_ep]
late = gs >= 0.7 * gs.max()
pre_fail = np.zeros(n, bool)
for l, f0 in zip(last, first):
    if bad[l]:
        pre_fail[max(f0, l - 9): l + 1] = True
fr = mts - PRE


def stats(mask, k):
    r = R[k]
    m = mask
    if m.sum() == 0:
        return {"rows": 0}
    t0, t1 = np.abs(r["tau0"][m]), np.abs(r["tau1"][m])
    tmax = np.maximum(t0, t1)
    excess = np.clip(t0, E24, E48) - E24
    lim = LIM[k]
    q = r["q"][m]
    return {
        "rows": int(m.sum()),
        "frac_tau0_gt24": float((t0 > E24).mean()),
        "frac_tau0_or_tau1_gt24": float((tmax > E24).mean()),
        "frac_DRupper_gt24": float((r["up"][m] > E24).mean()),
        "frac_DRlower_gt24": float((r["lo"][m] > E24).mean()),
        "frac_tau0_gt48": float((t0 > E48).mean()),
        "frac_gt20": float((t0 > 20).mean()),
        "tau0_abs_p50_p95_p99_max": [float(np.percentile(t0, p)) for p in (50, 95, 99)] + [float(t0.max())],
        "tau0_signed_p1_p99": [float(np.percentile(r["tau0"][m], 1)), float(np.percentile(r["tau0"][m], 99))],
        "mean_excess_48_over_24_Nm_all_rows": float(excess.mean()),
        "mean_excess_48_over_24_Nm_when_gt24": float(excess[t0 > E24].mean()) if (t0 > E24).any() else 0.0,
        "frac_gt24_static_part_alone": float((np.abs(r["tp"][m]) > E24).mean()),
        "frac_gt24_with_damping_sign_adding": float(((t0 > E24) & (np.sign(r["tp"][m]) == np.sign(r["td"][m]))).mean()),
        "q_abs_p50_p95": [float(np.percentile(np.abs(q), 50)), float(np.percentile(np.abs(q), 95))],
        "frac_q_beyond_0.9lim": float((np.abs(q) > 0.9 * lim).mean()),
        "frac_q_at_stop(>0.98lim)": float((np.abs(q) > 0.98 * lim).mean()),
        "frac_q_pos_at_stop": float((q > 0.98 * lim).mean()),
        "qd_abs_p95_p99": [float(np.percentile(np.abs(r["qd"][m]), 95)), float(np.percentile(np.abs(r["qd"][m]), 99))],
        "a_abs_frac_gt_0.95bound": float((np.abs(r["a"][m]) > 0.95 * lim).mean()),
    }


res = {"path": path, "rows": int(n), "episodes": int(len(first)), "success_episode_frac": float(succ_ep.mean()),
       "max_global_step": int(gs.max()), "joints": {}}
groups = {"all": np.ones(n, bool), "late": late, "late_success": late & succ, "late_pre_fail10": late & pre_fail}
if "largebox" in tag:
    phases = {"prepend": fr < 0, "stoop1_f0_104": (fr >= 0) & (fr <= 104), "deep1_f32_55": (fr >= 32) & (fr <= 55),
              "carry_f105_209": (fr >= 105) & (fr <= 209), "stoop2_f210_324": (fr >= 210) & (fr <= 324),
              "deep2_f284_299": (fr >= 284) & (fr <= 299), "append": fr >= 325}
    for p, m in phases.items():
        groups["late_" + p] = late & m
for k in J:
    res["joints"][k] = {g: stats(m, k) for g, m in groups.items()}
    # 20 phase bins (late) of the fraction > 24
    T = int(mts.max()) + 1
    b = np.minimum((mts / max(T - 1, 1) * 20).astype(int), 19)
    t0 = np.abs(R[k]["tau0"])
    res["joints"][k]["late_frac_gt24_by_phase_bin20"] = [float((t0[late & (b == i)] > E24).mean()) if (late & (b == i)).any() else None for i in range(20)]
    # episode-level: fraction of late episodes with at least one row > 24
    ep_any = np.zeros(len(first), bool)
    np.logical_or.at(ep_any, row_ep, t0 > E24)
    late_ep = late[first]
    res["joints"][k]["late_episodes_with_any_gt24"] = float(ep_any[late_ep].mean())
    res["joints"][k]["late_success_episodes_with_any_gt24"] = float(ep_any[late_ep & succ_ep].mean()) if (late_ep & succ_ep).any() else None
    res["joints"][k]["late_failed_episodes_with_any_gt24"] = float(ep_any[late_ep & bad[last]].mean()) if (late_ep & bad[last]).any() else None
# per-frame profile of waist pitch in late successful rows (largebox): q, a, tau0 medians
if "largebox" in tag:
    prof = []
    for fr_i in range(-100, 425, 5):
        m = late & succ & (fr == fr_i)
        if m.sum() < 20:
            continue
        r = R["waist_pitch"]
        prof.append([fr_i, int(m.sum()), float(np.median(r["q"][m])), float(np.median(r["a"][m])), float(np.median(r["tau0"][m])),
                     float(np.percentile(r["tau0"][m], 5)), float(np.percentile(r["tau0"][m], 95)), float((np.abs(r["tau0"][m]) > 24).mean())])
    res["waist_pitch_profile_late_success(frame,n,q_med,a_med,tau_med,tau_p5,tau_p95,frac_gt24)"] = prof
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: {g: {kk: v for kk, v in s.items() if kk in ("rows", "frac_tau0_gt24", "frac_DRupper_gt24", "tau0_abs_p50_p95_p99_max", "frac_q_at_stop(>0.98lim)")} for g, s in res["joints"][k].items() if isinstance(s, dict)} for k in J}, indent=1))
