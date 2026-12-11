#!/usr/bin/env python3
"""Waist, posture and balance of X2 largebox reference variants under the 48 Nm waist conditions (2026-12-10).

Independent of the builders (build_largebox_reference.py, fix_feet_com.py): nothing is imported from them. Training
MJCF, contacts / joint limits / friction loss off, so the static torque is the pure gravity torque.

Conditions measured (kp 40, kd 5, PD target within +-0.64 rad, effort 48 Nm):
  static   |gravity torque on waist_pitch_joint| per frame: max, and per stoop the time above 24 / 30 Nm
           (total and longest continuous stretch; 50 Hz).
  dynamic  perfect tracker: inverse dynamics with 21-frame cubic Savitzky-Golay velocities / accelerations of the
           central-difference tangent velocities (the measure of check_support_dynamics.py). Holding torque
           h = -tau_waist_pitch (positive when the motor resists forward flexion). Ceilings:
             phys     min(48, 40 (0.64 + q) + 5 qd)   from tau = kp (q* - q) - kd qd with q* = -0.64: the damper adds
                      holding torque while the waist flexes (qd > 0) and takes it away while it extends
             literal  min(48, 40 (0.64 + q) - 5 qd)   the formula as written in the task
           each also with the joint's 0.33 Nm friction loss taken off (as the existing tools do).
  roll     waist_roll torque (static and SG21) in the same frames; |pitch| + |roll| (two 24 Nm motors in a
           differential would limit the sum to 48).
  posture  trunk lean (torso_link z axis vs vertical), pelvis tilt (pelvis z axis vs vertical), lowest elbow / wrist /
           hand collision geom above the floor.
  balance  static CoM and SG21 ZMP (from the floating-base wrench) vs the hull of the sole-capsule end points within
           1 cm of the floor (the acceptance checks' support), in frames with a hull.

usage (retargeting python, repo root):
  python -B measure_largebox_waist48.py NAME=CLIP.npz [NAME=CLIP.npz ...] [--json OUT.json] [--md OUT.md] [--npz OUT.npz]
"""
from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
KP, KD, BOUND, EFFORT, FRICTION = 40.0, 5.0, 0.64, 48.0, 0.33
SEG = {"stoop1": (0, 105), "carry": (105, 210), "stoop2": (210, 325)}  # frames [a, b)
HOLD = {"stoop1": (15, 75), "stoop2": (240, 300)}  # deep parts (check_support_dynamics.py windows)


def lowest_z(m, d, g):
    p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    return p[2] - abs(R[2, 2]) * s[1] - s[0]


def hull_margin(pts, xy):
    """Signed distance of xy inside the convex hull of pts (m, < 0 outside); nan without a hull."""
    if len(pts) < 3:
        return np.nan
    try:
        h = ConvexHull(np.asarray(pts))
    except Exception:
        return np.nan
    v = h.equations[:, :2] @ xy + h.equations[:, 2]
    if (v <= 0).all():
        return float(-v.max())
    hp = np.asarray(pts)[h.vertices]  # outside: true distance to the boundary
    best = np.inf
    for i in range(len(hp)):
        a, b = hp[i], hp[(i + 1) % len(hp)]
        ab = b - a
        t = np.clip(np.dot(xy - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(xy - (a + t * ab)))
    return float(-best)


def runs(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return [(int(a), int(b - 1)) for a, b in zip(e[::2], e[1::2])]


def analyse(path, m):
    with np.load(path, allow_pickle=False) as f:
        q = np.array(f["joint_pos"], float)
        names = [str(n) for n in f["joint_names"]]
        fps = float(np.asarray(f["fps"]).reshape(-1)[0])
    assert [m.joint(i).name for i in range(1, m.njnt)] == names
    T, dt = len(q), 1.0 / fps
    d = mujoco.MjData(m)
    wpj, wrj = m.joint("waist_pitch_joint").id, m.joint("waist_roll_joint").id
    wp, wr, wq = m.jnt_dofadr[wpj], m.jnt_dofadr[wrj], m.jnt_qposadr[wpj]
    torso, pelvis = m.body("torso_link").id, m.body("pelvis").id
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    bname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    arm = [g for g in col if "elbow" in bname(g) or "wrist" in bname(g)]
    hand = [g for g in col if bname(g).endswith("wrist_roll_link")]
    sole = {s: [g for g in col if bname(g) == f"{s}_ankle_roll_link"] for s in ("left", "right")}
    mass = float(m.body_subtreemass[pelvis])

    o = {k: np.zeros(T) for k in ("st_wp", "st_wr", "lean", "pelvis_tilt", "pelvis_pitch", "arm_z", "hand_z", "com_margin",
                                  "id_wp", "id_wr", "zmp_margin", "wq", "wqd", "lsole", "rsole")}
    hulls, com = [], np.zeros((T, 2))
    for t in range(T):
        d.qpos[:] = q[t]
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        o["st_wp"][t], o["st_wr"][t] = d.qfrc_inverse[wp], d.qfrc_inverse[wr]
        Rt, Rp = d.xmat[torso].reshape(3, 3), d.xmat[pelvis].reshape(3, 3)
        o["lean"][t] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        o["pelvis_tilt"][t] = np.degrees(np.arccos(np.clip(Rp[2, 2], -1, 1)))
        o["pelvis_pitch"][t] = np.degrees(np.arctan2(-Rp[2, 0], Rp[2, 2]))  # + = pelvis x axis pointing down (forward)
        o["arm_z"][t] = min(lowest_z(m, d, g) for g in arm)
        o["hand_z"][t] = min(lowest_z(m, d, g) for g in hand)
        o["lsole"][t] = min(lowest_z(m, d, g) for g in sole["left"])
        o["rsole"][t] = min(lowest_z(m, d, g) for g in sole["right"])
        pts = []
        for g in sole["left"] + sole["right"]:
            if lowest_z(m, d, g) < 0.01:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
                pts += [(d.geom_xpos[g] + ax)[:2].copy(), (d.geom_xpos[g] - ax)[:2].copy()]
        hulls.append(pts)
        com[t] = d.subtree_com[pelvis][:2]
        o["com_margin"][t] = hull_margin(pts, com[t])
        # sanity: the static ZMP from the base wrench is the CoM projection
        F = d.qfrc_inverse[:3]
        Mo = Rp @ d.qfrc_inverse[3:6] + np.cross(d.xpos[pelvis], F)
        assert np.allclose([-Mo[1] / F[2], Mo[0] / F[2]], com[t], atol=1e-6) and abs(F[2] - mass * 9.81) < 1e-6
    # SG21 inverse dynamics
    qv = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qv[t], (b - a) * dt, q[a], q[b])
    qv_s = savgol_filter(qv, 21, 3, axis=0, mode="interp")
    qa_s = savgol_filter(qv, 21, 3, deriv=1, delta=dt, axis=0, mode="interp")
    for t in range(T):
        d.qpos[:] = q[t]
        d.qvel[:] = qv_s[t]
        d.qacc[:] = qa_s[t]
        mujoco.mj_inverse(m, d)
        o["id_wp"][t], o["id_wr"][t] = d.qfrc_inverse[wp], d.qfrc_inverse[wr]
        F = d.qfrc_inverse[:3]
        Mo = d.xmat[pelvis].reshape(3, 3) @ d.qfrc_inverse[3:6] + np.cross(d.xpos[pelvis], F)
        o["zmp_margin"][t] = hull_margin(hulls[t], np.array([-Mo[1] / F[2], Mo[0] / F[2]]))
    o["wq"], o["wqd"] = q[:, wq], qv_s[:, wp]
    o["both_down"] = (o["lsole"] < 0.01) & (o["rsole"] < 0.01)
    return o, q, names


def summarise(o):
    r = {}
    L = np.abs(o["st_wp"])
    assert (o["st_wp"][L > 5] < 0).all(), "the static waist-pitch load is expected to be a holding (negative) torque"
    r["static_wp_max"] = float(L.max())
    r["static_wp_argmax"] = int(L.argmax())
    for name, (a, b) in SEG.items():
        s = slice(a, b)
        r[f"{name}_static_wp_max"] = float(L[s].max())
        for thr in (24, 30, 35):
            rr = runs(L[s] > thr)
            r[f"{name}_over{thr}_total_s"] = float((L[s] > thr).sum() / 50.0)
            r[f"{name}_over{thr}_longest_s"] = float(max([y - x + 1 for x, y in rr], default=0) / 50.0)
            r[f"{name}_over{thr}_runs"] = [(x + a, y + a) for x, y in rr]
        r[f"{name}_lean_max"] = float(o["lean"][s].max())
        r[f"{name}_pelvis_tilt_max"] = float(o["pelvis_tilt"][s].max())
        r[f"{name}_arm_z_min_cm"] = float(o["arm_z"][s].min() * 100)
        r[f"{name}_hand_z_min_cm"] = float(o["hand_z"][s].min() * 100)
        ok = o["both_down"][s] & ~np.isnan(o["com_margin"][s])
        r[f"{name}_com_margin_min_cm"] = float(np.nanmin(o["com_margin"][s][ok]) * 100) if ok.any() else None
        r[f"{name}_com_margin_lt0"] = int((o["com_margin"][s][ok] < 0).sum())
        r[f"{name}_zmp_margin_min_cm"] = float(np.nanmin(o["zmp_margin"][s][ok]) * 100) if ok.any() else None
        r[f"{name}_zmp_margin_lt0"] = int((o["zmp_margin"][s][ok] < 0).sum())
        r[f"{name}_both_down_frames"] = int(ok.sum())
    for name, (a, b) in HOLD.items():
        s = slice(a, b)
        r[f"{name}_hold_lean_mean"] = float(o["lean"][s].mean())
        r[f"{name}_hold_com_margin_min_cm"] = float(np.nanmin(o["com_margin"][s]) * 100)
        r[f"{name}_hold_zmp_margin_min_cm"] = float(np.nanmin(o["zmp_margin"][s]) * 100)
        r[f"{name}_hold_arm_z_mean_cm"] = float(o["arm_z"][s].mean() * 100)
        r[f"{name}_hold_static_wp_mean"] = float(L[s].mean())
    r["pelvis_tilt_max"] = float(o["pelvis_tilt"].max())
    # dynamic waist pitch
    h = -o["id_wp"]
    r["id_hold_max"] = float(h.max())
    r["id_hold_argmax"] = int(h.argmax())
    ceil = {
        "phys": np.minimum(EFFORT, KP * (BOUND + o["wq"]) + KD * o["wqd"]),
        "literal": np.minimum(EFFORT, KP * (BOUND + o["wq"]) - KD * o["wqd"]),
    }
    for k, c in ceil.items():
        for tag, fr in (("", 0.0), ("_fric", FRICTION)):
            ex = h - (c - fr)
            r[f"id_over_{k}{tag}_frames"] = int((ex > 0).sum())
            r[f"id_over_{k}{tag}_max"] = float(max(ex.max(), 0.0))
            r[f"id_over_{k}{tag}_runs"] = runs(ex > 0)
            r[f"id_over_{k}{tag}_Nms"] = float(np.clip(ex, 0, None).sum() / 50.0)
        r[f"ceil_{k}_min"] = float(c.min())
    fwd = o["id_wp"] - np.minimum(EFFORT, KP * (BOUND - o["wq"]) - KD * o["wqd"])
    r["id_forward_over_frames"] = int((fwd > 0).sum())
    r["id_over_48_frames"] = int((np.abs(o["id_wp"]) > EFFORT).sum())
    r["static_ceiling_min"] = float((KP * (BOUND + o["wq"])).min())
    r["static_over_ceiling_frames"] = int((L > np.minimum(EFFORT, KP * (BOUND + o["wq"]))).sum())
    r["wq_max"], r["wq_min"] = float(o["wq"].max()), float(o["wq"].min())
    # roll
    r["static_wr_absmax"] = float(np.abs(o["st_wr"]).max())
    r["id_wr_absmax"] = float(np.abs(o["id_wr"]).max())
    for tag, p, rl in (("static", o["st_wp"], o["st_wr"]), ("id", o["id_wp"], o["id_wr"])):
        s = np.abs(p) + np.abs(rl)
        t = int(s.argmax())
        r[f"{tag}_sum_max"] = float(s[t])
        r[f"{tag}_sum_argmax"] = t
        r[f"{tag}_sum_pitch_at"] = float(abs(p[t]))
        r[f"{tag}_sum_roll_at"] = float(abs(rl[t]))
        r[f"{tag}_sum_over48_frames"] = int((s > 48).sum())
        r[f"{tag}_sum_over48_runs"] = runs(s > 48)
        r[f"{tag}_roll_at_pitch_max"] = float(abs(rl[int(np.abs(p).argmax())]))
        hi = L > 24  # the frames whose static waist-pitch load is above 24 Nm
        r[f"{tag}_roll_absmax_where_static_pitch_over24"] = float(np.abs(rl[hi]).max()) if hi.any() else None
        for name, (a, b) in SEG.items():
            r[f"{tag}_sum_max_{name}"] = float(s[a:b].max())
    return r


def fmt(x, n=1):
    return "-" if x is None else f"{x:.{n}f}"


def table(R):
    names = list(R)
    rows = []
    add = lambda label, f: rows.append([label] + [f(R[n]) for n in names])  # noqa: E731
    add("static waist-pitch load, max (Nm) [frame]", lambda r: f"{r['static_wp_max']:.1f} [f{r['static_wp_argmax']}]")
    for thr in (24, 30):
        add(f"time above {thr} Nm, stoop 1 / 2: total (s)",
            lambda r, thr=thr: f"{r[f'stoop1_over{thr}_total_s']:.2f} / {r[f'stoop2_over{thr}_total_s']:.2f}")
        add(f"time above {thr} Nm, stoop 1 / 2: longest stretch (s)",
            lambda r, thr=thr: f"{r[f'stoop1_over{thr}_longest_s']:.2f} / {r[f'stoop2_over{thr}_longest_s']:.2f}")
    add("frames above 24 Nm in the carry (105-209)", lambda r: f"{int(r['carry_over24_total_s'] * 50)}")
    add("SG21 holding torque, max (Nm) [frame]", lambda r: f"{r['id_hold_max']:.1f} [f{r['id_hold_argmax']}]")
    add("over ceiling min(48, 40(0.64+q)+5qd): frames / max excess (Nm)",
        lambda r: f"{r['id_over_phys_frames']} / {r['id_over_phys_max']:.1f}")
    add("over ceiling min(48, 40(0.64+q)-5qd) (as written): frames / max (Nm)",
        lambda r: f"{r['id_over_literal_frames']} / {r['id_over_literal_max']:.1f}")
    add("... with 0.33 Nm friction off the ceiling (+5qd): frames / max (Nm)",
        lambda r: f"{r['id_over_phys_fric_frames']} / {r['id_over_phys_fric_max']:.1f}")
    add("frames with |SG21 waist pitch| > 48 Nm", lambda r: f"{r['id_over_48_frames']}")
    add("trunk lean max, stoop 1 / 2 (deg)", lambda r: f"{r['stoop1_lean_max']:.1f} / {r['stoop2_lean_max']:.1f}")
    add("trunk lean mean in the holds f15-74 / f240-299 (deg)",
        lambda r: f"{r['stoop1_hold_lean_mean']:.1f} / {r['stoop2_hold_lean_mean']:.1f}")
    add("pelvis tilt max, stoop 1 / 2 (deg)", lambda r: f"{r['stoop1_pelvis_tilt_max']:.1f} / {r['stoop2_pelvis_tilt_max']:.1f}")
    add("lowest arm geom above the floor, stoop 1 / 2 (cm)",
        lambda r: f"{r['stoop1_arm_z_min_cm']:.1f} / {r['stoop2_arm_z_min_cm']:.1f}")
    add("static CoM margin, min in the holds f15-74 / f240-299 (cm)",
        lambda r: f"{r['stoop1_hold_com_margin_min_cm']:.1f} / {r['stoop2_hold_com_margin_min_cm']:.1f}")
    add("static CoM margin, min over stoop 1 / carry / stoop 2, both feet down (cm)",
        lambda r: " / ".join(fmt(r[f"{s}_com_margin_min_cm"]) for s in SEG))
    add("SG21 ZMP margin, min in the holds f15-74 / f240-299 (cm)",
        lambda r: f"{r['stoop1_hold_zmp_margin_min_cm']:.1f} / {r['stoop2_hold_zmp_margin_min_cm']:.1f}")
    add("SG21 ZMP margin, min over stoop 1 / carry / stoop 2, both feet down (cm)",
        lambda r: " / ".join(fmt(r[f"{s}_zmp_margin_min_cm"]) for s in SEG))
    add("frames with the ZMP outside, stoop 1 / carry / stoop 2",
        lambda r: " / ".join(str(r[f"{s}_zmp_margin_lt0"]) for s in SEG))
    add("waist roll |torque| max, static / SG21 (Nm)", lambda r: f"{r['static_wr_absmax']:.1f} / {r['id_wr_absmax']:.1f}")
    add("waist roll |torque| max in the frames with static pitch > 24 Nm, static / SG21 (Nm)",
        lambda r: f"{fmt(r['static_roll_absmax_where_static_pitch_over24'])} / {fmt(r['id_roll_absmax_where_static_pitch_over24'])}")
    add("static |pitch|+|roll| max (Nm) [frame: pitch + roll]",
        lambda r: f"{r['static_sum_max']:.1f} [f{r['static_sum_argmax']}: {r['static_sum_pitch_at']:.1f} + {r['static_sum_roll_at']:.1f}]")
    add("SG21 |pitch|+|roll| max (Nm) [frame: pitch + roll]",
        lambda r: f"{r['id_sum_max']:.1f} [f{r['id_sum_argmax']}: {r['id_sum_pitch_at']:.1f} + {r['id_sum_roll_at']:.1f}]")
    add("frames with |pitch|+|roll| > 48 Nm, static / SG21",
        lambda r: f"{r['static_sum_over48_frames']} / {r['id_sum_over48_frames']}")
    out = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", help="NAME=PATH.npz")
    ap.add_argument("--mjcf", default=TRAIN_MJCF)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--npz", default=None)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(a.mjcf)
    m.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
                           | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
    R, arrays = {}, {}
    for item in a.clips:
        name, path = item.split("=", 1)
        o, _, _ = analyse(path, m)
        R[name] = summarise(o)
        R[name]["file"] = path
        arrays.update({f"{name}_{k}": v for k, v in o.items()})
    md = table(R)
    print(md)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md + "\n")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(R, f, indent=1)
    if a.npz:
        np.savez(a.npz, **arrays)


if __name__ == "__main__":
    main()
