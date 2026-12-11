#!/usr/bin/env python3
"""Checks of a rule-processed X2 reference against its input (plain MuJoCo; independent of apply_reference_rules.py).

Per clip, before vs after:
  schema      same keys, shapes, dtypes, fps, joint and body names
  limits      every joint inside its range in every frame (largest excess); ankle pitch / roll distance to their limits
  speed       frame-to-frame joint speed against the URDF velocity limits (largest share, frames over the limit);
              a joint may be over its limit only where the input is, and then by no more than 1 % over the input's peak
  fk          body_pos_w / body_quat_w / body_lin_vel_w / body_ang_vel_w against forward kinematics of joint_pos and
              joint_vel (as scripts/limit_wbt_motion_joint_velocity.forward_kinematics); joint_vel against the
              converter's finite differences of joint_pos. Positions and orientations must agree to 1e-6; the
              velocities must be no further off than the input's own (the inputs' pelvis linear velocity is a few
              mm/s off the current model: they were converted before an inertial change)
  floor       deepest sole point, frames with a sole point below the floor
  touchdowns  (measure_reference_feet.analyse, paired in order) tilt, ankle angles, descent speed, and how far the
              sole centre at the contact frame moved (mm) and turned (deg) against the input
  change      largest change per joint, of the root position and of the root orientation
  com         static CoM margin to the support polygon (hull of the sole points within 1 cm of the floor); report only
  legs        smallest left-leg / right-leg collision-geom distance; frames where it got worse while under 4 mm
  root        largest single-frame root acceleration; the same on top of the root's own smooth motion (SG11)

usage (retargeting python, repo root):
  python check_reference_rules.py --mjcf MODEL.xml --urdf ROBOT.urdf BEFORE.npz AFTER.npz [--json OUT.json]
Exit code 0 when schema, limits, fk, floor and legs hold for AFTER; 2 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
import measure_reference_feet as mrf  # noqa: E402
from limit_wbt_motion_joint_velocity import BODY_KEYS, forward_kinematics  # noqa: E402

SIDES = ("left", "right")
MEASURE = SimpleNamespace(contact=0.015, touch=0.005, v_slow=0.25, gap=2, min_run=6, swing_min=0.03, flat=3.0)


def quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_to_rotvec(q):
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-12, v / np.maximum(s, 1e-12) * ang, 2 * v)


def converter_qvel(qpos, dt):
    """Root and joint velocities as convert_data_format_mj.py computes them (central differences)."""
    lin = np.gradient(qpos[:, :3], dt, axis=0)
    rq = qpos[:, 3:7]
    omega = quat_to_rotvec(quat_mul(rq[2:], rq[:-2] * np.array([1, -1, -1, -1]))) / (2 * dt)
    omega = np.concatenate([omega[:1], omega, omega[-1:]], 0)
    return np.concatenate([lin, omega, np.gradient(qpos[:, 7:], dt, axis=0)], 1)


def hull_margin(pts, xy):
    """Signed distance of xy inside the convex hull of pts (negative: outside)."""
    if len(pts) < 3:
        return np.nan
    try:
        h = ConvexHull(pts)
    except Exception:
        return np.nan
    v = h.equations[:, :2] @ xy + h.equations[:, 2]
    if (v <= 0).all():
        return float(-v.max())
    hp = pts[h.vertices]
    best = np.inf
    for i in range(len(hp)):
        p, q = hp[i], hp[(i + 1) % len(hp)]
        t = np.clip(np.dot(xy - p, q - p) / max(np.dot(q - p, q - p), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(xy - (p + t * (q - p))))
    return float(-best)


def analyse(path, model, vlim):
    d = np.load(path, allow_pickle=False)
    names = [str(n) for n in d["joint_names"]]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    dt = 1.0 / fps
    q = d["joint_pos"]
    T = len(q)
    assert [model.joint(i).name for i in range(1, model.njnt)] == names, "joint order of the model and the clip differ"
    data = mujoco.MjData(model)
    rng = np.array([model.jnt_range[model.joint(n).id] for n in names])
    feet = {s: model.body(f"{s}_ankle_roll_link").id for s in SIDES}
    sole = {s: mrf.sole_points(model, b) for s, b in feet.items()}
    col = [g for g in range(model.ngeom) if (model.geom_contype[g] or model.geom_conaffinity[g]) and model.geom_bodyid[g] != 0]
    bname = lambda g: model.body(model.geom_bodyid[g]).name  # noqa: E731
    leg = lambda g, s: bname(g).startswith(s) and any(k in bname(g) for k in ("hip", "knee", "ankle"))  # noqa: E731
    pairs = [(g1, g2) for g1 in col for g2 in col if leg(g1, "left") and leg(g2, "right")]
    out = dict(file=str(path), frames=T, fps=fps)
    # limits
    exc = np.maximum(rng[:, 0] - q[:, 7:], q[:, 7:] - rng[:, 1])
    out["limit_excess_max_deg"] = float(np.degrees(exc.max()))
    out["limit_violations"] = int((exc > 1e-6).sum())
    out["limit_worst_joint"] = names[int(np.argmax(exc.max(0)))]
    for s in SIDES:
        for j in ("ankle_pitch", "ankle_roll"):
            i = names.index(f"{s}_{j}_joint")
            out[f"{s}_{j}_inside_min_deg"] = float(np.degrees(-exc[:, i].max()))
            out[f"{s}_{j}_frames_within_0.1deg_of_limit"] = int((exc[:, i] > -np.radians(0.1)).sum())
    # speed
    sp = np.abs(np.diff(q[:, 7:], axis=0)) / dt / vlim
    out["speed_share_max"] = float(sp.max())
    out["speed_worst_joint"] = names[int(np.argmax(sp.max(0)))]
    out["speed_frames_over_limit"] = int((sp > 1.0 + 1e-9).any(1).sum())
    out["speed_share_per_joint"] = {n: float(v) for n, v in zip(names, sp.max(0))}
    out["joint_vel_share_max"] = float((np.abs(d["joint_vel"][:, 6:]) / vlim).max())
    # fk
    fk = forward_kinematics(model, q, d["joint_vel"])
    out["fk_err"] = {k: float(np.abs(fk[k] - d[k]).max()) for k in BODY_KEYS}
    qe = np.minimum(np.abs(fk["body_quat_w"] - d["body_quat_w"]).max(-1), np.abs(fk["body_quat_w"] + d["body_quat_w"]).max(-1))
    out["fk_err"]["body_quat_w"] = float(qe.max())
    out["joint_vel_err"] = float(np.abs(converter_qvel(q, dt) - d["joint_vel"]).max())
    # per-frame geometry
    low = {s: np.zeros(T) for s in SIDES}
    cen = {s: np.zeros((T, 3)) for s in SIDES}
    yaw = {s: np.zeros(T) for s in SIDES}
    margin, legd, both = np.full(T, np.nan), np.zeros(T), np.zeros(T, bool)
    for t in range(T):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        sup = []
        for s, b in feet.items():
            c, r = sole[s]
            R = data.xmat[b].reshape(3, 3)
            w = data.xpos[b] + c @ R.T
            bot = w[:, 2] - r
            low[s][t] = bot.min()
            cl = np.append(c[:, :2].mean(0), (c[:, 2] - r).min())
            cen[s][t] = data.xpos[b] + R @ cl
            yaw[s][t] = np.arctan2(R[1, 0], R[0, 0])
            sup += list(w[bot < 0.01, :2])
        both[t] = all(low[s][t] < 0.01 for s in SIDES)
        margin[t] = hull_margin(np.array(sup), data.subtree_com[1][:2]) if len(sup) >= 3 else np.nan
        legd[t] = min(mujoco.mj_geomDistance(model, data, g1, g2, 0.3, None) for g1, g2 in pairs)
    out["sole_low_min_mm"] = float(min(low[s].min() for s in SIDES) * 1e3)
    out["sole_frames_below_floor"] = int(((low["left"] < -5e-5) | (low["right"] < -5e-5)).sum())
    out["sole_frames_below_5mm"] = int(((low["left"] < -5e-3) | (low["right"] < -5e-3)).sum())
    ok = ~np.isnan(margin)
    out["com"] = dict(frames_with_support=int(ok.sum()), margin_min_cm=float(np.nanmin(margin) * 100), margin_median_cm=float(np.nanmedian(margin) * 100),
                      frames_outside=int((margin[ok] < 0).sum()), frames_outside_both_feet_down=int((margin[ok & both] < 0).sum()),
                      frames_both_feet_down=int((ok & both).sum()),
                      margin_min_both_feet_down_cm=float(np.nanmin(margin[ok & both]) * 100) if (ok & both).any() else float("nan"))
    out["leg_dist_min_mm"] = float(legd.min() * 1e3)
    out["leg_dist_argmin"] = int(np.argmin(legd))
    r = q[:, :3]
    acc = np.diff(r, 2, axis=0) / dt**2
    tr = np.diff(savgol_filter(r, 11, 3, axis=0, mode="interp"), 2, axis=0) / dt**2
    out["root_acc_max"] = float(np.abs(acc).max())
    out["root_acc_max_xyz"] = [float(v) for v in np.abs(acc).max(0)]
    out["root_acc_jitter_max"] = float(np.abs(acc - tr).max())
    out["root_acc_trend_max"] = float(np.abs(tr).max())
    feet_meas = mrf.analyse(Path(path), model, MEASURE)
    out["measure"] = feet_meas
    return out, dict(q=q, low=low, cen=cen, yaw=yaw, margin=margin, legd=legd, names=names, d=d, dt=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(a.mjcf)
    b_ = np.load(a.before, allow_pickle=False)
    names = [str(n) for n in b_["joint_names"]]
    vl = {}
    for j in ET.parse(a.urdf).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity"):
            vl[j.get("name")] = float(lim.get("velocity"))
    vlim = np.array([vl[n] for n in names])
    B, b = analyse(a.before, model, vlim)
    A, c = analyse(a.after, model, vlim)
    res = dict(before=B, after=A)
    ok = {}
    # schema
    da, db = c["d"], b["d"]
    schema = (set(da.files) == set(db.files) and all(da[k].shape == db[k].shape and da[k].dtype == db[k].dtype for k in db.files)
              and np.array_equal(da["fps"], db["fps"]) and np.array_equal(da["joint_names"], db["joint_names"])
              and np.array_equal(da["body_names"], db["body_names"]))
    ok["schema (keys, shapes, dtypes, fps, names) unchanged"] = bool(schema)
    T, dt = len(c["q"]), c["dt"]
    print(f"== {a.after}\n   against {a.before}  ({T} frames, {A['fps']:.0f} Hz)")
    row = lambda lab, x, y: print(f"  {lab:58s} {x:>22s} -> {y:>22s}")  # noqa: E731
    row("joint-limit violations (joint-frames) / largest excess deg", f"{B['limit_violations']} / {max(B['limit_excess_max_deg'], 0):.3f}",
        f"{A['limit_violations']} / {max(A['limit_excess_max_deg'], 0):.3f}")
    ok["every joint inside its range in every frame"] = A["limit_violations"] == 0
    for s in SIDES:
        row(f"{s} ankle pitch / roll: closest to a limit (deg)",
            f"{B[f'{s}_ankle_pitch_inside_min_deg']:.2f} / {B[f'{s}_ankle_roll_inside_min_deg']:.2f}",
            f"{A[f'{s}_ankle_pitch_inside_min_deg']:.2f} / {A[f'{s}_ankle_roll_inside_min_deg']:.2f}")
        row(f"{s} ankle pitch / roll: frames on a limit (< 0.1 deg)",
            f"{B[f'{s}_ankle_pitch_frames_within_0.1deg_of_limit']} / {B[f'{s}_ankle_roll_frames_within_0.1deg_of_limit']}",
            f"{A[f'{s}_ankle_pitch_frames_within_0.1deg_of_limit']} / {A[f'{s}_ankle_roll_frames_within_0.1deg_of_limit']}")
    row("joint speed / URDF limit: largest share (joint)", f"{B['speed_share_max']:.2f} ({B['speed_worst_joint'][:-6]})",
        f"{A['speed_share_max']:.2f} ({A['speed_worst_joint'][:-6]})")
    row("frames with a joint over its speed limit", str(B["speed_frames_over_limit"]), str(A["speed_frames_over_limit"]))
    # (1 %: where the input itself is over a limit, the same joint peak re-solved under a de-jittered pelvis)
    ok["joint speeds within the URDF limits (or within 1 % of the input's own peak)"] = bool(
        all(A["speed_share_per_joint"][n] <= max(1.0, 1.01 * B["speed_share_per_joint"][n]) + 1e-9 for n in names))
    worse = [(n, B["speed_share_per_joint"][n], A["speed_share_per_joint"][n]) for n in names
             if A["speed_share_per_joint"][n] > B["speed_share_per_joint"][n] + 0.02 and A["speed_share_per_joint"][n] > 0.5]
    if worse:
        print("      joints whose largest speed share went up (and is over 0.5): "
              + ", ".join(f"{n[:-6]} {x:.2f} -> {y:.2f}" for n, x, y in worse))
    row("body arrays vs FK(joint_pos, joint_vel): pos m / quat", f"{B['fk_err']['body_pos_w']:.1e} / {B['fk_err']['body_quat_w']:.1e}",
        f"{A['fk_err']['body_pos_w']:.1e} / {A['fk_err']['body_quat_w']:.1e}")
    row("   lin vel m/s / ang vel rad/s", f"{B['fk_err']['body_lin_vel_w']:.1e} / {B['fk_err']['body_ang_vel_w']:.1e}",
        f"{A['fk_err']['body_lin_vel_w']:.1e} / {A['fk_err']['body_ang_vel_w']:.1e}")
    row("joint_vel vs finite differences of joint_pos", f"{B['joint_vel_err']:.1e}", f"{A['joint_vel_err']:.1e}")
    # (the inputs' pelvis linear velocity is a few mm/s off the current model's FK: converted before an inertial change)
    ok["body arrays consistent with forward kinematics (pos, quat 1e-6; velocities no further off than the input's + 1e-6)"] = bool(
        A["fk_err"]["body_pos_w"] < 1e-6 and A["fk_err"]["body_quat_w"] < 1e-6
        and A["fk_err"]["body_lin_vel_w"] < B["fk_err"]["body_lin_vel_w"] + 1e-6
        and A["fk_err"]["body_ang_vel_w"] < B["fk_err"]["body_ang_vel_w"] + 1e-6 and A["joint_vel_err"] < B["joint_vel_err"] + 1e-6)
    row("deepest sole point mm / frames below the floor / below -5 mm",
        f"{B['sole_low_min_mm']:.1f} / {B['sole_frames_below_floor']} / {B['sole_frames_below_5mm']}",
        f"{A['sole_low_min_mm']:.2f} / {A['sole_frames_below_floor']} / {A['sole_frames_below_5mm']}")
    ok["no sole point below the floor (0.05 mm)"] = A["sole_frames_below_floor"] == 0
    row("root single-frame acceleration max m/s2 (x / y / z)", " / ".join(f"{v:.1f}" for v in B["root_acc_max_xyz"]),
        " / ".join(f"{v:.1f}" for v in A["root_acc_max_xyz"]))
    row("   of the smooth motion (SG11) / on top of it", f"{B['root_acc_trend_max']:.1f} / {B['root_acc_jitter_max']:.1f}",
        f"{A['root_acc_trend_max']:.1f} / {A['root_acc_jitter_max']:.1f}")
    row("static CoM margin to the support, min / median cm", f"{B['com']['margin_min_cm']:.1f} / {B['com']['margin_median_cm']:.1f}",
        f"{A['com']['margin_min_cm']:.1f} / {A['com']['margin_median_cm']:.1f}")
    row("   frames outside / frames with a support", f"{B['com']['frames_outside']} / {B['com']['frames_with_support']}",
        f"{A['com']['frames_outside']} / {A['com']['frames_with_support']}")
    row("   both feet down: frames outside / frames, min cm",
        f"{B['com']['frames_outside_both_feet_down']} / {B['com']['frames_both_feet_down']}, {B['com']['margin_min_both_feet_down_cm']:.1f}",
        f"{A['com']['frames_outside_both_feet_down']} / {A['com']['frames_both_feet_down']}, {A['com']['margin_min_both_feet_down_cm']:.1f}")
    row("leg-leg clearance min mm (frame)", f"{B['leg_dist_min_mm']:.1f} ({B['leg_dist_argmin']})", f"{A['leg_dist_min_mm']:.1f} ({A['leg_dist_argmin']})")
    wl = (c["legd"] < b["legd"] - 1e-4) & (c["legd"] < 0.004)
    res["leg_worse_frames"] = [int(t) for t in np.flatnonzero(wl)]
    print(f"      frames where the legs are closer than in the input and closer than 4 mm: {int(wl.sum())}"
          + (f" (worst frame {int(np.argmin(np.where(wl, c['legd'] - b['legd'], 0)))}: {b['legd'][np.argmin(np.where(wl, c['legd'] - b['legd'], 0))] * 1e3:.1f}"
             f" -> {c['legd'][np.argmin(np.where(wl, c['legd'] - b['legd'], 0))] * 1e3:.1f} mm)" if wl.any() else ""))
    ok["leg-leg clearance no worse than the input (or >= 4 mm)"] = not wl.any()
    # changes
    dq = np.degrees(np.abs(c["q"][:, 7:] - b["q"][:, 7:]))
    order = np.argsort(-dq.max(0))
    res["joint_change_max_deg"] = {names[j]: float(dq[:, j].max()) for j in order}
    print("  largest change per joint (deg): " + ", ".join(f"{names[j][:-6]} {dq[:, j].max():.1f}" for j in order if dq[:, j].max() > 0.05))
    dr = c["q"][:, :3] - b["q"][:, :3]
    qa, qb = c["q"][:, 3:7], b["q"][:, 3:7]
    dang = np.degrees(np.linalg.norm(quat_to_rotvec(quat_mul(qa, qb * np.array([1, -1, -1, -1]))), axis=1))
    res["root_change"] = dict(pos_max_mm=float(np.linalg.norm(dr, axis=1).max() * 1e3), xyz_max_mm=[float(v) for v in np.abs(dr).max(0) * 1e3],
                              up_max_mm=float(dr[:, 2].max() * 1e3), down_max_mm=float(-dr[:, 2].min() * 1e3), ori_max_deg=float(dang.max()))
    print(f"  root: position change max {np.linalg.norm(dr, axis=1).max() * 1e3:.1f} mm (x / y / z {np.abs(dr).max(0)[0] * 1e3:.1f} / "
          f"{np.abs(dr).max(0)[1] * 1e3:.1f} / {np.abs(dr).max(0)[2] * 1e3:.1f}; down {-dr[:, 2].min() * 1e3:.1f}, up {dr[:, 2].max() * 1e3:.1f}), "
          f"orientation change max {dang.max():.2f} deg")
    # touchdowns, paired in order (the processed clip keeps the contact frames)
    print("  touchdowns (measure_reference_feet): frame, tilt deg (toe_up / roll), edge, ankle pitch / roll deg, descent last frame "
          "(mean 0.5-5 cm) m/s, frames to stop")
    res["touchdowns"] = []
    for s in SIDES:
        eb, ea = B["measure"]["feet"][s]["touchdowns"], A["measure"]["feet"][s]["touchdowns"]
        ia = [names.index(f"{s}_ankle_pitch_joint"), names.index(f"{s}_ankle_roll_joint")]
        for i, x in enumerate(eb):
            y = min(ea, key=lambda e: abs(e["frame"] - x["frame"])) if ea else None
            if y is not None and abs(y["frame"] - x["frame"]) > 6:
                y = None
            ab = np.degrees(b["q"][x["frame"], [7 + j for j in ia]])
            line = (f"    {s:5s} {x['frame']:4d}: tilt {x['tilt']:5.1f} ({x['toe_up']:+6.1f} / {x['roll']:+6.1f}) {x['edge']:15s} ankle "
                    f"{ab[0]:+6.1f} / {ab[1]:+6.1f}, vz {x['vz_last']:+.2f} ({x['vz_band']:+.2f}), stop {x['stop']:2d}")
            rec = dict(side=s, before=x, before_ankle=[float(v) for v in ab])
            if y is None:
                print(line + "  ->  (no touchdown found in the processed clip)")
            else:
                aa = np.degrees(c["q"][y["frame"], [7 + j for j in ia]])
                mv = np.linalg.norm(c["cen"][s][y["frame"], :2] - b["cen"][s][x["frame"], :2]) * 1e3
                tn = np.degrees((c["yaw"][s][y["frame"]] - b["yaw"][s][x["frame"]] + np.pi) % (2 * np.pi) - np.pi)
                print(line + f"\n       -> {y['frame']:4d}: tilt {y['tilt']:5.2f} ({y['toe_up']:+6.2f} / {y['roll']:+6.2f}) {y['edge']:15s} ankle "
                      f"{aa[0]:+6.1f} / {aa[1]:+6.1f}, vz {y['vz_last']:+.2f} ({y['vz_band']:+.2f}), stop {y['stop']:2d};  sole centre at contact "
                      f"moved {mv:.0f} mm, turned {tn:+.1f} deg")
                rec.update(after=y, after_ankle=[float(v) for v in aa], moved_mm=float(mv), turned_deg=float(tn))
            res["touchdowns"].append(rec)
    for s in SIDES:
        extra = [e for e in A["measure"]["feet"][s]["touchdowns"]
                 if not any(abs(e["frame"] - x["frame"]) <= 6 for x in B["measure"]["feet"][s]["touchdowns"])]
        for y in extra:
            print(f"    {s:5s} (new) {y['frame']:4d}: tilt {y['tilt']:5.2f} ({y['toe_up']:+6.2f} / {y['roll']:+6.2f}) {y['edge']}, vz {y['vz_last']:+.2f}")
    print("  " + "; ".join(f"{k}: {'OK' if v else 'FAIL'}" for k, v in ok.items()))
    res["checks"] = ok
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))
    return 0 if all(ok.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
