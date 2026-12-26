#!/usr/bin/env python3
"""Landing check of whole-body-tracking teachers from the rollouts of measure_wbt_rollout.py (numpy only).

Per rollout (first episode of every env only):
  * touchdowns: a foot force rising above 20 N after >= 80 ms below it. For each one, from the last pre-contact state
    (5 ms resolution): vertical and total speed of the sole point that is lowest at contact, sole tilt (pitch: toe down
    positive, roll), height spread of the sole (how far the highest sole point is above the lowest), mean and peak
    vertical speed over the last 10 cm of the descent, peak force in the next 100 ms (in body weights), bounce (the
    foot unloading again within 0.4 s, and how high the sole gets), peak pelvis angular speed and peak unclipped PD
    torque demand of the landing leg in the next 0.2 s, slide of the sole in the next 0.2 s.
    Touchdowns are grouped per foot by clip frame; a group needs >= 30 % of the envs. Each group is matched to the
    nearest touchdown of the same foot in the reference clip (same definitions, 50 Hz).
  * stance: sole tilt and horizontal sole speed while the foot is loaded, short unloadings (< 80 ms) per 10 s.
  * whole clip: completion, peak PD torque demand per joint against the effort limit, non-foot contacts.
Sole points: the 14 end points of the 7 sole cylinders of the X2 ankle_roll_link (bottom 73.2 mm below the link frame,
x -56 mm (heel) .. +132 mm (toe), y +-45 mm) and the contact point below the frame (URDF x2_ultra_29dof.urdf, as in
validation/results/x2_loco/fast_sac_eval/touchdown_events.py).
Heights are measured from the sole height while standing in the default-pose prepend (about 3 mm above z = 0).

usage (repo root; any python with numpy):
  python validation/results/x2_reference_rules/landing_check/analyze_landing.py OUT_DIR NAME=ROLLOUT.npz [NAME=...]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = "/home/cai/holosoma"
PRE = 100  # default-pose prepend (motion steps)
DT = 0.005
THR = 20.0  # N
MIN_AIR = 16  # physics steps (80 ms)
_CYL = [(0.0375, -0.045, 0.135), (0.038, -0.03, 0.174), (0.038, -0.015, 0.184), (0.038, 0.0, 0.188),
        (0.038, 0.015, 0.184), (0.038, 0.03, 0.174), (0.0375, 0.045, 0.135)]
SOLE = np.array([(x0 + s * L / 2, y, -0.0732) for x0, y, L in _CYL for s in (-1, 1)] + [(0.0, 0.0, -0.0732)])
LEG = {"L": ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint"],
       "R": ["right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
             "right_ankle_pitch_joint", "right_ankle_roll_joint"]}


def qmat(q):  # wxyz -> (..., 3, 3)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def sole_state(pos, quat):
    """pos (..., 3), quat wxyz (..., 4) -> sole points world (..., P, 3), pitch (toe down +, deg), roll (deg), tilt (deg)."""
    R = qmat(quat.astype(np.float64))
    pts = pos[..., None, :].astype(np.float64) + np.einsum("...ij,pj->...pi", R, SOLE)
    pitch = np.degrees(np.arcsin(np.clip(-R[..., 2, 0], -1, 1)))
    roll = np.degrees(np.arcsin(np.clip(R[..., 2, 1], -1, 1)))
    tilt = np.degrees(np.arccos(np.clip(R[..., 2, 2], -1, 1)))
    return pts, pitch, roll, tilt


def resolve(path):
    if os.path.isabs(path):
        return path
    for base in (os.path.join(REPO, "src/holosoma"), REPO):  # preset paths are relative to src/holosoma, command-line overrides to the repo root
        if os.path.exists(os.path.join(base, path)):
            return os.path.join(base, path)
    return os.path.join(REPO, "src/holosoma", path)


def clip_of(d):
    """clip of a rollout; the default kick2 path held k070s (602 motion steps) until 2026-12-26, the 1.15x clip (609) since"""
    m = str(d["motion_file"])
    old = m.endswith("motions/x2_ultra_29dof/whole_body_tracking/fight1_subject3_frames_5000_5241_mj.npz") and int(d["motion_steps"]) == 602
    return os.path.join(REPO, "validation/results/x2_reference_rules/kick2/fight1_subject3_frames_5000_5241_mj.npz") if old else m


def reference(motion_file):
    d = np.load(resolve(motion_file), allow_pickle=True)
    bn = [str(b) for b in d["body_names"]]
    jn = [str(j) for j in d["joint_names"]]
    out = {"T": len(d["body_pos_w"]), "joint_names": jn, "q": np.asarray(d["joint_pos"])[:, 7:],
           "pelvis_quat": np.asarray(d["body_quat_w"])[:, bn.index("pelvis")]}
    for side, name in (("L", "left_ankle_roll_link"), ("R", "right_ankle_roll_link")):
        i = bn.index(name)
        pts, pitch, roll, tilt = sole_state(np.asarray(d["body_pos_w"])[:, i], np.asarray(d["body_quat_w"])[:, i])
        out[side] = dict(pts=pts, pitch=pitch, roll=roll, tilt=tilt, low=pts[..., 2].min(-1),
                         ankle_z=np.asarray(d["body_pos_w"])[:, i, 2])
    floor = min(np.quantile(out[s]["low"], 0.2) for s in "LR")  # stance level of the clip
    out["floor"] = float(floor)
    out["lands"] = {}
    for side in "LR":
        h = out[side]["low"] - floor
        lands, air, peak = [], 0, 0.0
        for f in range(1, len(h)):
            if h[f - 1] > 0.006:
                air += 1
                peak = max(peak, h[f - 1])
            if h[f] <= 0.006 and h[f - 1] > 0.006:
                if air >= 4 and peak > 0.012:
                    p = out[side]["pts"]
                    k = int(p[f, :, 2].argmin())
                    v = (p[f, k] - p[f - 1, k]) * 50.0
                    j = f - 1
                    while j > 0 and h[j] < 0.10 and h[j - 1] > h[j] - 1e-4:  # back to 10 cm, or to the apex of a low swing
                        j -= 1
                    lands.append(dict(frame=f, vz=float(-v[2]), speed=float(np.linalg.norm(v)), pitch=float(out[side]["pitch"][f - 1]),
                                      roll=float(out[side]["roll"][f - 1]), tilt=float(out[side]["tilt"][f - 1]),
                                      apex=float(peak), last10=float((h[j] - h[f]) / max((f - j) / 50.0, 1e-9)), last10_h=float(h[j])))
                air, peak = 0, 0.0
        out["lands"][side] = lands
    return out


def analyze(name, path):
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    N = T * K
    kb = [str(b) for b in d["kin_bodies"]]
    fb = [str(b) for b in d["foot_bodies"]]
    dn = [str(j) for j in d["dof_names"]]
    bn = [str(b) for b in d["body_names"]]
    msteps = int(d["motion_steps"])
    ref = reference(clip_of(d))
    kin = d["kin"].reshape(N, E, len(kb), 13)
    step = d["step"]  # (T, E)
    dones = d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)  # control step of the first done
    step_end = step[t_done, np.arange(E)]
    complete = dones.any(0) & (step_end >= msteps - 3)
    valid_n = 4 * t_done + 4  # physics samples of the first episode
    frame = (np.repeat(step, K, axis=0) + np.tile(np.arange(K) / K, T)[:, None]) - PRE  # (N, E) clip frame
    moving = np.repeat(step > 0, K, axis=0)

    res = {"name": name, "rollout": path, "motion_file": str(d["motion_file"]), "envs": E, "complete": int(complete.sum()),
           "fail_frames": sorted((step_end[~complete] - PRE).tolist()), "ref_floor": ref["floor"]}

    # body weight from the standing part of the prepend
    fz = {s: d["fxyz"].reshape(N, E, len(fb), 3)[:, :, fb.index(f"{'left' if s == 'L' else 'right'}_ankle_roll_link")] for s in "LR"}
    fn = {s: np.linalg.norm(fz[s], axis=-1) for s in "LR"}
    stand = (frame > -70) & (frame < -10) & moving
    bw = np.array([(fn["L"][:, e] + fn["R"][:, e])[stand[:, e]].mean() if stand[:, e].any() else np.nan for e in range(E)])
    bw = np.where(np.isfinite(bw), bw, np.nanmedian(bw))
    res["body_weight_N"] = float(np.nanmedian(bw))

    pel = kin[:, :, kb.index("pelvis")]
    pel_w = np.linalg.norm(pel[..., 10:13], axis=-1)
    tau_pd = np.abs(d["tau_pd"].reshape(N, E, -1))
    eff = np.asarray(d["effort_limit"], np.float64)

    ev_all, stance = [], {}
    for s in "LR":
        fk = kin[:, :, kb.index(f"{'left' if s == 'L' else 'right'}_ankle_roll_link")]
        pts, pitch, roll, tilt = sole_state(fk[..., 0:3], fk[..., 3:7])
        low = pts[..., 2].min(-1)  # (N, E)
        g0 = np.array([np.median(low[stand[:, e], e]) if stand[:, e].any() else 0.003 for e in range(E)])
        h = low - g0[None]
        con = fn[s] > THR
        cp = pts[:, :, -1]  # contact point below the frame
        leg = [dn.index(j) for j in LEG[s]]
        st_tilt, st_slip, chatter, st_time = [], [], 0, 0.0
        for e in range(E):
            n = int(valid_n[e])
            c = con[:n, e]
            edges = np.flatnonzero(c[1:] & ~c[:-1]) + 1
            falls = np.flatnonzero(~c[1:] & c[:-1]) + 1
            for i in edges:
                prev = falls[falls < i]
                air = i - (prev[-1] if len(prev) else 0)
                if frame[i, e] < 0:
                    continue
                if air < MIN_AIR:
                    chatter += 1
                    continue
                a0 = i - air
                apex = float(h[a0:i + 1, e].max())
                k = int(pts[i, e, :, 2].argmin())
                v = (pts[i, e, k] - pts[i - 1, e, k]) / DT
                j = i
                while j > a0 and h[j, e] < 0.10:
                    j -= 1
                if h[j, e] < 0.10:  # the swing never reached 10 cm: descent from its apex
                    j = a0 + int(h[a0:i + 1, e].argmax())
                seg = h[j:i + 1, e]
                last10 = (seg[0] - seg[-1]) / max((i - j) * DT, 1e-9)
                vz_seg = -np.diff(seg) / DT if len(seg) > 1 else np.array([0.0])
                w100, w200, w400 = min(i + 20, n), min(i + 40, n), min(i + 80, n)
                nxt = falls[(falls > i) & (falls < w400)]
                bounce_h, bounce = 0.0, 0
                if len(nxt):
                    b0 = nxt[0]
                    re = edges[edges > b0]
                    b1 = min(re[0] if len(re) else w400, w400)
                    if b1 - b0 >= 2:
                        bounce, bounce_h = 1, float(h[b0:b1 + 1, e].max())
                slide = float(np.linalg.norm(cp[w200 - 1, e, :2] - cp[i, e, :2])) if w200 - 1 > i else 0.0
                pk = tau_pd[i:w200, e][:, leg].max(0) if w200 > i else np.zeros(len(leg))
                ev_all.append(dict(env=e, side=s, i=int(i), frame=float(frame[i, e]), air_s=air * DT, apex=apex,
                                   vz=float(-v[2]), speed=float(np.linalg.norm(v)), pitch=float(pitch[i, e]), roll=float(roll[i, e]),
                                   tilt=float(tilt[i, e]), spread=float(pts[i, e, :, 2].max() - pts[i, e, :, 2].min()),
                                   last10=float(last10), last10_h=float(seg[0]), last10_peak=float(vz_seg.max()),
                                   peak_bw=float(fn[s][i:w100, e].max() / bw[e]), bounce=bounce, bounce_h=bounce_h,
                                   pel_w=float(pel_w[i:w200, e].max()) if w200 > i else 0.0, slide=slide,
                                   tau_knee=float(pk[3]), tau_hip_roll=float(pk[1]), tau_hip_pitch=float(pk[0]),
                                   tau_ankle_pitch=float(pk[4]), done_within=bool(n - i < 100 and not complete[e])))
            m = c & (frame[:n, e] >= 0)
            st_time += m.sum() * DT
            st_tilt.append(tilt[:n, e][m])
            sp = np.linalg.norm(np.diff(cp[:n, e, :2], axis=0), axis=-1) / DT
            st_slip.append(sp[m[1:] & m[:-1]])
        st_tilt, st_slip = np.concatenate(st_tilt), np.concatenate(st_slip)
        stance[s] = dict(time_s=float(st_time), tilt_p50=float(np.median(st_tilt)), tilt_p95=float(np.quantile(st_tilt, 0.95)),
                         tilt_over5=float(100 * np.mean(st_tilt > 5)), slip_p95=float(np.quantile(st_slip, 0.95)),
                         slip_over02=float(100 * np.mean(st_slip > 0.2)), short_unload_per10s=float(chatter / max(st_time, 1e-9) * 10))
    res["stance"] = stance

    # group the touchdowns per foot by clip frame
    groups = []
    for s in "LR":
        ev = sorted((x for x in ev_all if x["side"] == s), key=lambda x: x["frame"])
        cur = []
        for x in ev + [None]:
            if x is not None and (not cur or x["frame"] - cur[-1]["frame"] <= 8):
                cur.append(x)
                continue
            if cur:
                envs = {y["env"] for y in cur}
                if len(envs) >= 0.3 * E:
                    f0 = float(np.median([y["frame"] for y in cur]))
                    rl = min(ref["lands"][s], key=lambda r: abs(r["frame"] - f0), default=None)
                    if rl is not None and abs(rl["frame"] - f0) > 25:
                        rl = None
                    agg = {k: [float(np.quantile([y[k] for y in cur], p)) for p in (0.1, 0.5, 0.9)]
                           for k in ("frame", "vz", "speed", "pitch", "roll", "tilt", "spread", "last10", "last10_h", "last10_peak",
                                     "peak_bw", "bounce_h", "pel_w", "slide", "tau_knee", "tau_hip_roll", "tau_hip_pitch",
                                     "tau_ankle_pitch", "apex", "air_s")}
                    groups.append(dict(side=s, frame=f0, n=len(cur), envs=len(envs), ref=rl, agg=agg,
                                       bounce_pct=100 * float(np.mean([y["bounce"] for y in cur])),
                                       flat5_pct=100 * float(np.mean([y["tilt"] <= 5 for y in cur])),
                                       slow_pct=100 * float(np.mean([y["last10_peak"] <= 0.5 for y in cur])),
                                       vz05_pct=100 * float(np.mean([y["vz"] <= 0.5 for y in cur])),
                                       fail_after_pct=100 * float(np.mean([y["done_within"] for y in cur]))))
            cur = [x] if x is not None else []
    groups.sort(key=lambda g: g["frame"])
    res["groups"] = groups
    res["ref_lands"] = ref["lands"]
    res["touchdowns_total"] = len(ev_all)
    res["events"] = ev_all
    res["complete_envs"] = np.flatnonzero(complete).tolist()

    # whole clip: PD demand against the effort limit, non-foot contacts
    first = np.arange(N)[:, None] < valid_n[None]
    inclip = first & (frame >= 0)
    dem = np.where(inclip[..., None], tau_pd, 0.0)
    peak = dem.max(0)  # (E, ndof)
    over = (np.where(inclip[..., None], tau_pd > eff[None, None] * 1.0001, False)).sum(0) * DT  # seconds above the limit
    res["torque"] = {dn[j]: dict(limit=float(eff[j]), peak_p50=float(np.median(peak[:, j])), peak_max=float(peak[:, j].max()),
                                 over_s_p50=float(np.median(over[:, j]))) for j in range(len(dn))}
    cm = d["contact_max"]  # (T, E, nb)
    firstc = (np.arange(T)[:, None] <= t_done[None]) & (step >= PRE)
    bz = d["body_pos"][..., 2]
    res["contacts"] = {}
    for b, nme in enumerate(bn):
        if "ankle_roll" in nme or "foot" in nme:
            continue
        hit = firstc & (cm[:, :, b] > 1.0)
        if hit.any():
            res["contacts"][nme] = dict(envs=int(hit.any(0).sum()), steps_p50=float(np.median(hit.sum(0)[hit.any(0)])),
                                        force_max=float(cm[:, :, b][hit].max()), z_min=float(bz[:, :, b][hit].min()),
                                        z_p50=float(np.median(bz[:, :, b][hit])))
    return res


def fmt(a, nd=2, scale=1.0):
    return f"{a[1] * scale:.{nd}f} ({a[0] * scale:.{nd}f}~{a[2] * scale:.{nd}f})"


def report(results):
    L = []
    for r in results:
        L.append(f"## {r['name']}\n")
        L.append(f"- rollout `{os.path.relpath(r['rollout'], REPO)}`, reference `{os.path.relpath(resolve(r['motion_file']), REPO)}`")
        L.append(f"- complete {r['complete']} / {r['envs']}; failures end at clip frames {r['fail_frames']}")
        L.append(f"- body weight {r['body_weight_N']:.0f} N; touchdowns in total {r['touchdowns_total']}\n")
        L.append("| foot | clip frame (ref) | n (envs) | vertical speed m/s | ref | total speed m/s | sole tilt deg | ref | pitch / roll deg | sole spread cm | last 10 cm: mean / peak m/s (ref mean) | flat <= 5 deg | peak <= 0.5 m/s | peak force BW | bounce % (height cm) | pelvis ang. speed rad/s | PD demand knee / hip roll / hip pitch Nm | slide cm | fall within 0.5 s |")
        L.append("|" + "---|" * 19)
        for g in r["groups"]:
            a, rf = g["agg"], g["ref"]
            L.append(
                f"| {g['side']} | {a['frame'][1]:.0f} ({rf['frame'] if rf else '-'}) | {g['n']} ({g['envs']}) | {fmt(a['vz'])} | "
                f"{rf['vz']:.2f} | {fmt(a['speed'])} | {fmt(a['tilt'], 1)} | {rf['tilt']:.1f} | {a['pitch'][1]:.0f} / {a['roll'][1]:.0f} | "
                f"{fmt(a['spread'], 1, 100)} | {a['last10'][1]:.2f} / {fmt(a['last10_peak'])} ({rf['last10']:.2f}) | {g['flat5_pct']:.0f} % | "
                f"{g['slow_pct']:.0f} % | {fmt(a['peak_bw'], 1)} | {g['bounce_pct']:.0f} % ({a['bounce_h'][2] * 100:.1f}) | {fmt(a['pel_w'], 1)} | "
                f"{a['tau_knee'][1]:.0f} / {a['tau_hip_roll'][1]:.0f} / {a['tau_hip_pitch'][1]:.0f} | {fmt(a['slide'], 1, 100)} | {g['fail_after_pct']:.0f} % |"
                if rf else
                f"| {g['side']} | {a['frame'][1]:.0f} (-) | {g['n']} ({g['envs']}) | {fmt(a['vz'])} | - | {fmt(a['speed'])} | {fmt(a['tilt'], 1)} | - | "
                f"{a['pitch'][1]:.0f} / {a['roll'][1]:.0f} | {fmt(a['spread'], 1, 100)} | {a['last10'][1]:.2f} / {fmt(a['last10_peak'])} (-) | "
                f"{g['flat5_pct']:.0f} % | {g['slow_pct']:.0f} % | {fmt(a['peak_bw'], 1)} | {g['bounce_pct']:.0f} % ({a['bounce_h'][2] * 100:.1f}) | "
                f"{fmt(a['pel_w'], 1)} | {a['tau_knee'][1]:.0f} / {a['tau_hip_roll'][1]:.0f} / {a['tau_hip_pitch'][1]:.0f} | {fmt(a['slide'], 1, 100)} | {g['fail_after_pct']:.0f} % |")
        L.append("\nvalues: median (p10~p90) over the touchdowns of the group. Reference touchdowns: "
                 + "; ".join(f"{s} " + ", ".join(f"f{x['frame']} vz {x['vz']:.2f} tilt {x['tilt']:.1f}" for x in r["ref_lands"][s]) for s in "LR") + "\n")
        st = r["stance"]
        L.append("| stance | loaded time s | sole tilt p50 / p95 deg | time tilted > 5 deg | sole speed p95 m/s | time sliding > 0.2 m/s | short unloadings per 10 s |")
        L.append("|---|---|---|---|---|---|---|")
        for s in "LR":
            x = st[s]
            L.append(f"| {s} | {x['time_s']:.0f} | {x['tilt_p50']:.1f} / {x['tilt_p95']:.1f} | {x['tilt_over5']:.1f} % | {x['slip_p95']:.2f} | "
                     f"{x['slip_over02']:.1f} % | {x['short_unload_per10s']:.1f} |")
        tq = sorted(r["torque"].items(), key=lambda kv: -kv[1]["peak_p50"] / kv[1]["limit"])[:8]
        L.append("\nPD torque demand against the effort limit (largest ratios; peak over the clip, median env / worst env; seconds above the limit, median env):\n")
        L.append("| joint | limit Nm | peak p50 | peak max | s above limit |")
        L.append("|---|---|---|---|---|")
        for j, x in tq:
            L.append(f"| {j} | {x['limit']:.0f} | {x['peak_p50']:.0f} | {x['peak_max']:.0f} | {x['over_s_p50']:.2f} |")
        if r["contacts"]:
            L.append("\nNon-foot contacts above 1 N inside the clip (self-contact included): "
                     + "; ".join(f"{b}: {x['envs']} envs, {x['steps_p50']:.0f} steps, max {x['force_max']:.0f} N, height p50 {x['z_p50']:.2f} m (min {x['z_min']:.2f})"
                                 for b, x in sorted(r["contacts"].items(), key=lambda kv: -kv[1]["envs"])))
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    results = [analyze(*a.split("=", 1)) for a in sys.argv[2:]]
    json.dump(results, open(f"{out}/landing.json", "w"), indent=1)
    text = report(results)
    open(f"{out}/landing_tables.md", "w").write(text)
    print(text)
