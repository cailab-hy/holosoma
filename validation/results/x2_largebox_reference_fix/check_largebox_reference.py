#!/usr/bin/env python3
"""Acceptance checks for an edited X2 largebox reference clip (sub3_largebox_003_mj.npz).

The edit must make the two stoops feasible for the X2 waist motor without the hands on the floor, while changing as
little as possible. Hard checks (all must pass):

  H1 schema      same keys, shapes, dtypes, fps, joint and body names as the original
  H2 fk          body_pos_w / body_quat_w equal the forward kinematics of joint_pos (conversion MJCF)
  H3 vel         joint_vel and body velocities = original + (converter-style derivative of new - of old)
  H4 waist_load  static gravity torque on waist_pitch <= --cap in every frame (training MJCF, contacts off)
  H5 waist_band  waist_pitch <= soft limit 0.9*0.314 in every edited frame (keeps the perfect tracker off the stop);
                 with --release N the N edited frames next to each kept frame may instead ramp back to the clip value
                 (waist_pitch <= the original's in that frame), because the clip holds waist_pitch >= 0.3056 rad in
                 every frame and the protected carry frames would otherwise force a one-frame step
  H6 hands       lowest elbow/wrist/hand collision geom >= --hand-clearance above the floor in every frame
  H7 feet        where a foot touches the floor in the original (lowest sole geom < 1 cm), its ankle_roll_link
                 pose moves <= 5 mm / 1 deg; no sole goes deeper into the floor than in the original (+2 mm)
  H8 limits      joints inside their hard limits; frame-to-frame joint speed <= 0.9 x URDF velocity limit
  H9 support     static CoM projection vs the convex hull of the sole-capsule end points within 1 cm of the floor:
                 >= --com-margin inside in edited double-support frames whose original static waist load is over
                 the cap; in the other edited frames no worse than min(--com-margin, original) - 5 mm
  H10 self       in edited frames: forearm/hand vs legs, pelvis, torso, other forearm >= 3 mm (the retarget keeps
                 5 mm, the original sits at 4.4-5.0 mm); leg vs leg >= 3 mm; torso vs legs >= 0 mm (training capsules)
  H11 untouched  frames --keep A B are bit-identical to the original in every array

Soft metrics (reported, for minimality and for comparing variants): edited frames, joint / body changes, torso lean,
hand height, perfect-tracker limits_dof_pos penalty, inverse-dynamics waist torques, joint accelerations.

usage (retargeting python, repo root):
  python check_largebox_reference.py ORIG.npz CAND.npz [--cap 24] [--release 10] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

CONV_MJCF = "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml"
TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
URDF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf"
BODY_KEYS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
SEGMENTS = {"stoop1 f0-104": (0, 105), "carry f105-209": (105, 210), "stoop2 f210-324": (210, 325)}


def train_model():
    spec = mujoco.MjSpec.from_file(TRAIN_MJCF)
    for pr in list(spec.pairs):
        spec.delete(pr)
    for ex in list(spec.excludes):
        spec.delete(ex)
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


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
    """Root and joint velocities exactly as convert_data_format_mj.py computes them (incl. its world-frame
    root angular velocity written into the free joint)."""
    lin = np.gradient(qpos[:, :3], dt, axis=0)
    rot = qpos[:, 3:7]
    conj = rot[:-2] * np.array([1, -1, -1, -1])
    omega = quat_to_rotvec(quat_mul(rot[2:], conj)) / (2 * dt)
    omega = np.concatenate([omega[:1], omega, omega[-1:]], 0)
    dof = np.gradient(qpos[:, 7:], dt, axis=0)
    return np.concatenate([lin, omega, dof], 1)


def fk_states(model, qpos, qvel):
    data = mujoco.MjData(model)
    out = {k: [] for k in BODY_KEYS}
    v = np.zeros((model.nbody, 6))
    for qp, qv in zip(qpos, qvel):
        data.qpos[:] = qp
        data.qvel[:] = qv
        mujoco.mj_forward(model, data)
        for b in range(model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, v[b], 0)
        out["body_pos_w"].append(data.xpos.copy())
        out["body_quat_w"].append(data.xquat.copy())
        out["body_lin_vel_w"].append(v[:, 3:6].copy())
        out["body_ang_vel_w"].append(v[:, 0:3].copy())
    return {k: np.stack(x) for k, x in out.items()}  # the clip keeps the world body (index 0)


def lowest_z(m, d, g):
    p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    return p[2] - abs(R[2, 2]) * s[1] - s[0]


def hull_margin(points, xy):
    if len(points) < 3:
        return np.nan
    try:
        h = ConvexHull(points)
    except Exception:
        return np.nan
    return float(np.min(-(h.equations[:, :2] @ xy + h.equations[:, 2])))


def analyse(clip, m, mc, idx):
    """Per-frame quantities of one clip on the training model m (masses, collision) and conversion model mc."""
    d, dc = mujoco.MjData(m), mujoco.MjData(mc)
    q = clip["joint_pos"]
    T = len(q)
    dt = 1.0 / float(clip["fps"][0])
    out = {k: np.zeros(T) for k in ("static_wp", "static_wr", "lean", "hand_z", "com_margin", "self_arm", "self_leg",
                                    "self_trunk", "lsole", "rsole", "id_wp", "id_wr", "limit_pen")}
    out["lfoot_contact"] = np.zeros(T, bool)
    out["rfoot_contact"] = np.zeros(T, bool)
    qv = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qv[t], (b - a) * dt, q[a], q[b])
    qa = np.gradient(qv, dt, axis=0)
    soft_lo, soft_hi = idx["soft_lo"], idx["soft_hi"]
    for t in range(T):
        d.qpos[:] = q[t]
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        out["static_wp"][t] = d.qfrc_inverse[idx["wp_dof"]]
        out["static_wr"][t] = d.qfrc_inverse[idx["wr_dof"]]
        out["lean"][t] = np.degrees(np.arccos(np.clip(d.xmat[idx["torso"]].reshape(3, 3)[2, 2], -1, 1)))
        out["hand_z"][t] = min(lowest_z(m, d, g) for g in idx["arm_geoms"])
        out["lsole"][t] = min(lowest_z(m, d, g) for g in idx["lsole"])
        out["rsole"][t] = min(lowest_z(m, d, g) for g in idx["rsole"])
        out["lfoot_contact"][t] = out["lsole"][t] < 0.01
        out["rfoot_contact"][t] = out["rsole"][t] < 0.01
        dist = lambda pairs: min(mujoco.mj_geomDistance(m, d, g1, g2, 0.2, None) for g1, g2 in pairs)
        out["self_arm"][t] = dist(idx["pairs_arm"])
        out["self_leg"][t] = dist(idx["pairs_leg"])
        out["self_trunk"][t] = dist(idx["pairs_trunk"])
        com = d.subtree_com[idx["pelvis"]][:2]
        # support polygon: both end points of every sole capsule whose lowest point is within 1 cm of the floor
        pts = []
        for g in idx["lsole"] + idx["rsole"]:
            if lowest_z(m, d, g) < 0.01:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
                pts += [(d.geom_xpos[g] + ax)[:2], (d.geom_xpos[g] - ax)[:2]]
        out["com_margin"][t] = hull_margin(np.array(pts), com) if len(pts) >= 3 else np.nan
        jq = q[t, 7:]
        out["limit_pen"][t] = np.sum(np.clip(soft_lo - jq, 0, None) + np.clip(jq - soft_hi, 0, None))
        d.qpos[:] = q[t]
        d.qvel[:] = qv[t]
        d.qacc[:] = qa[t]
        mujoco.mj_inverse(m, d)
        out["id_wp"][t] = d.qfrc_inverse[idx["wp_dof"]]
        out["id_wr"][t] = d.qfrc_inverse[idx["wr_dof"]]
    out["jacc"] = np.abs(np.diff(q[:, 7:], 2, axis=0)) / dt**2
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("orig")
    ap.add_argument("cand")
    ap.add_argument("--cap", type=float, default=24.0, help="max static waist-pitch gravity torque (Nm)")
    ap.add_argument("--hand-clearance", type=float, default=0.03)
    ap.add_argument("--com-margin", type=float, default=0.02)
    ap.add_argument("--keep", type=int, nargs=2, default=[115, 195], help="frames that must stay bit-identical")
    ap.add_argument("--release", type=int, default=0,
                    help="edited frames next to a kept frame allowed to ramp waist_pitch back to the clip value (H5)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    with np.load(a.orig) as f:
        o = {k: np.array(f[k]) for k in f.files}
    with np.load(a.cand) as f:
        c = {k: np.array(f[k]) for k in f.files}
    m, mc = train_model(), mujoco.MjModel.from_xml_path(CONV_MJCF)
    T = len(o["joint_pos"])
    dt = 1.0 / float(o["fps"][0])
    checks, soft = {}, {}

    # H1 schema
    ok = set(o) == set(c) and all(o[k].shape == c[k].shape and o[k].dtype == c[k].dtype for k in o)
    ok = ok and all(np.array_equal(o[k], c[k]) for k in ("fps", "joint_names", "body_names"))
    checks["H1 schema"] = (bool(ok), "same keys/shapes/dtypes/names/fps" if ok else "schema differs")
    if not ok:
        print(checks)
        return 1

    names = [str(n) for n in o["joint_names"]]
    jr = np.array([m.jnt_range[m.joint(n).id] for n in names])
    mid, rng = jr.mean(1), jr[:, 1] - jr[:, 0]
    idx = {
        "wp_dof": m.jnt_dofadr[m.joint("waist_pitch_joint").id], "wr_dof": m.jnt_dofadr[m.joint("waist_roll_joint").id],
        "torso": m.body("torso_link").id, "pelvis": m.body("pelvis").id,
        "soft_lo": mid - 0.45 * rng, "soft_hi": mid + 0.45 * rng,
        "markers": [mc.body(f"{s}_foot_contact_{i}").id for s in ("left", "right") for i in range(1, 6)],
    }
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    bname = lambda g: m.body(m.geom_bodyid[g]).name
    side = lambda g: "l" if bname(g).startswith("left") else ("r" if bname(g).startswith("right") else "c")
    arm = [g for g in col if any(k in bname(g) for k in ("elbow", "wrist"))]
    legs = [g for g in col if any(k in bname(g) for k in ("hip", "knee", "ankle"))]
    trunk = [g for g in col if bname(g) in ("torso_link",)]
    pelvis = [g for g in col if bname(g) == "pelvis"]
    idx["arm_geoms"] = arm
    idx["lsole"] = [g for g in col if bname(g) == "left_ankle_roll_link"]
    idx["rsole"] = [g for g in col if bname(g) == "right_ankle_roll_link"]
    idx["pairs_arm"] = [(g1, g2) for g1 in arm for g2 in legs + trunk + pelvis] + \
        [(g1, g2) for g1 in arm for g2 in arm if side(g1) == "l" and side(g2) == "r"]
    idx["pairs_leg"] = [(g1, g2) for g1 in legs for g2 in legs if side(g1) == "l" and side(g2) == "r"]
    idx["pairs_trunk"] = [(g1, g2) for g1 in trunk for g2 in legs]

    edited = np.abs(c["joint_pos"] - o["joint_pos"]).max(1) > 1e-9
    soft["edited_frames"] = int(edited.sum())
    soft["edited_ranges"] = [[int(r[0]), int(r[-1])] for r in np.split(np.flatnonzero(edited), np.flatnonzero(np.diff(np.flatnonzero(edited)) > 1) + 1) if len(r)]

    # H2 fk
    zero = np.zeros((T, mc.nv))
    fk_c = fk_states(mc, c["joint_pos"], converter_qvel(c["joint_pos"], dt))
    pos_err = np.abs(fk_c["body_pos_w"] - c["body_pos_w"]).max()
    qd = np.abs(np.abs((fk_c["body_quat_w"] * c["body_quat_w"]).sum(-1)) - 1).max()
    checks["H2 fk"] = (bool(pos_err < 1e-6 and qd < 1e-6), f"body pos err {pos_err:.2e} m, quat err {qd:.2e}")

    # H3 velocities, converter convention, difference-add
    exp_qvel = o["joint_vel"] + converter_qvel(c["joint_pos"], dt) - converter_qvel(o["joint_pos"], dt)
    qv_err = np.abs(exp_qvel - c["joint_vel"]).max()
    fk_o = fk_states(mc, o["joint_pos"], o["joint_vel"])
    fk_cv = fk_states(mc, c["joint_pos"], c["joint_vel"])
    bv_err = max(np.abs(o[k] + fk_cv[k] - fk_o[k] - c[k]).max() for k in ("body_lin_vel_w", "body_ang_vel_w"))
    checks["H3 vel"] = (bool(qv_err < 1e-6 and bv_err < 1e-6), f"joint_vel err {qv_err:.2e}, body vel err {bv_err:.2e}")

    A, B = analyse(o, m, mc, idx), analyse(c, m, mc, idx)

    # H4 waist load
    worst = np.abs(B["static_wp"]).max()
    checks["H4 waist_load"] = (bool(worst <= a.cap + 1e-6), f"max static waist-pitch torque {worst:.1f} Nm (cap {a.cap}), "
                               f"frames over cap {int((np.abs(B['static_wp']) > a.cap).sum())} (orig {int((np.abs(A['static_wp']) > a.cap).sum())})")
    # H5 waist band
    wp = c["joint_pos"][:, 7 + names.index("waist_pitch_joint")]
    band = idx["soft_hi"][names.index("waist_pitch_joint")]
    release = np.zeros(T, bool)
    if a.release > 0:
        kept = np.flatnonzero(~edited)
        for t in np.flatnonzero(edited):
            release[t] = len(kept) > 0 and np.abs(kept - t).min() <= a.release
    wp_o = o["joint_pos"][:, 7 + names.index("waist_pitch_joint")]
    over = edited & ~release & (wp > band + 1e-9)
    rel_bad = release & (wp > wp_o + 1e-9)
    checks["H5 waist_band"] = (bool(not over.any() and not rel_bad.any()),
                               f"edited frames with waist_pitch > {band:.4f}: {int(over.sum())} outside the release frames"
                               f" (release frames {int(release.sum())}, above band {int((release & (wp > band + 1e-9)).sum())},"
                               f" above the original {int(rel_bad.sum())}); max {wp[edited & ~release].max() if (edited & ~release).any() else np.nan:.4f}")
    # H6 hands
    checks["H6 hands"] = (bool(B["hand_z"].min() >= a.hand_clearance), f"min arm-geom height {B['hand_z'].min()*100:.1f} cm "
                          f"(orig {A['hand_z'].min()*100:.1f}), frames < {a.hand_clearance*100:.0f} cm: {int((B['hand_z'] < a.hand_clearance).sum())}")
    # H7 feet
    bn = [str(n) for n in o["body_names"]]
    worst_p, worst_r = 0.0, 0.0
    for s, key in (("left", "lfoot_contact"), ("right", "rfoot_contact")):
        b = bn.index(f"{s}_ankle_roll_link")
        mk = A[key]
        if mk.any():
            worst_p = max(worst_p, np.linalg.norm(c["body_pos_w"][mk, b] - o["body_pos_w"][mk, b], axis=-1).max())
            dq = np.abs((c["body_quat_w"][mk, b] * o["body_quat_w"][mk, b]).sum(-1)).clip(0, 1)
            worst_r = max(worst_r, np.degrees(2 * np.arccos(dq)).max())
    deeper = min((B["lsole"] - np.minimum(A["lsole"], 0)).min(), (B["rsole"] - np.minimum(A["rsole"], 0)).min())
    checks["H7 feet"] = (bool(worst_p <= 0.005 and worst_r <= 1.0 and deeper >= -0.002),
                         f"stance-foot change {worst_p*1000:.1f} mm / {worst_r:.2f} deg; extra floor penetration {max(-deeper, 0)*1000:.1f} mm")
    # H8 limits
    jq = c["joint_pos"][:, 7:]
    hard = (jq < jr[:, 0] - 1e-6) | (jq > jr[:, 1] + 1e-6)
    vlim = {}
    for j in ET.parse(URDF).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity"):
            vlim[j.get("name")] = float(lim.get("velocity"))
    vl = np.array([vlim[n] for n in names])
    share = (np.abs(np.diff(jq, axis=0)) / dt / vl).max(0)
    share_o = (np.abs(np.diff(o["joint_pos"][:, 7:], axis=0)) / dt / vl).max(0)
    bad_v = share > max(0.9, 1e-9) + 1e-6
    checks["H8 limits"] = (bool(not hard.any() and not (bad_v & (share > share_o + 1e-9)).any()),
                           f"hard-limit violations {int(hard.sum())}; max speed share {share.max():.2f} (orig {share_o.max():.2f}, "
                           f"{names[int(share.argmax())]})")
    # H9 support: core = frames whose ORIGINAL static waist load exceeds the cap (the stoops being fixed);
    # there the CoM must be >= --com-margin inside the support; in other edited (blend) frames it may not get
    # worse than min(--com-margin, original margin) - 5 mm
    ds = edited & B["lfoot_contact"] & B["rfoot_contact"] & ~np.isnan(B["com_margin"])
    core = ds & (np.abs(A["static_wp"]) > a.cap)
    blend = ds & ~core
    orig_m = np.nan_to_num(A["com_margin"], nan=-1.0)
    ok_core = (B["com_margin"][core] >= a.com_margin).all()
    ok_blend = (B["com_margin"][blend] >= np.minimum(a.com_margin, orig_m[blend]) - 0.005).all()
    mc_ = B["com_margin"][core]
    checks["H9 support"] = (bool(ok_core and ok_blend),
                            f"core double-support frames {int(core.sum())}: CoM margin min {mc_.min()*100 if len(mc_) else np.nan:.1f} cm "
                            f"(orig {np.nanmin(A['com_margin'][core])*100 if core.any() else np.nan:.1f}); blend frames {int(blend.sum())}: "
                            f"worst shortfall vs allowed {np.min(B['com_margin'][blend] - (np.minimum(a.com_margin, orig_m[blend]) - 0.005))*100 if blend.any() else np.nan:.1f} cm; "
                            f"core frames NOT in double support: {int((edited & (np.abs(A['static_wp']) > a.cap) & ~ds).sum())}")
    # H10 self collision
    sa, sl, st = B["self_arm"][edited], B["self_leg"][edited], B["self_trunk"][edited]
    ok = (sa.min() >= 0.003 and sl.min() >= 0.003 and st.min() >= 0.0) if edited.any() else True
    checks["H10 self"] = (bool(ok), f"edited frames min distance: forearm {sa.min()*1000 if len(sa) else np.nan:.1f} mm, "
                          f"leg-leg {sl.min()*1000 if len(sl) else np.nan:.1f} mm, torso-leg {st.min()*1000 if len(st) else np.nan:.1f} mm")
    # H11 untouched
    k0, k1 = a.keep
    same = all(np.array_equal(o[k][k0:k1 + 1], c[k][k0:k1 + 1]) for k in ("joint_pos", "joint_vel") + BODY_KEYS)
    checks["H11 untouched"] = (bool(same), f"frames {k0}-{k1} bit-identical: {same}")

    # soft metrics
    dq = np.degrees(np.abs(c["joint_pos"][:, 7:] - o["joint_pos"][:, 7:]))
    soft["max_joint_change_deg"] = {names[j]: round(float(dq[:, j].max()), 1) for j in np.argsort(-dq.max(0))[:8]}
    soft["root_pos_change_cm_max"] = round(float(np.linalg.norm(c["joint_pos"][:, :3] - o["joint_pos"][:, :3], axis=1).max() * 100), 1)
    for b in ("torso_link", "left_hand_tcp", "right_hand_tcp", "pelvis"):
        soft[f"{b}_move_cm_max"] = round(float(np.linalg.norm(c["body_pos_w"][:, bn.index(b)] - o["body_pos_w"][:, bn.index(b)], axis=-1).max() * 100), 1)
    seg = {}
    for name, (s0, s1) in SEGMENTS.items():
        s = slice(s0, s1)
        seg[name] = {
            "lean_max_deg": [round(float(A["lean"][s].max()), 1), round(float(B["lean"][s].max()), 1)],
            "static_wp_max_Nm": [round(float(np.abs(A["static_wp"][s]).max()), 1), round(float(np.abs(B["static_wp"][s]).max()), 1)],
            "hand_min_cm": [round(float(A["hand_z"][s].min() * 100), 1), round(float(B["hand_z"][s].min() * 100), 1)],
            "id_wp_absmax_Nm": [round(float(np.abs(A["id_wp"][s]).max()), 1), round(float(np.abs(B["id_wp"][s]).max()), 1)],
            "id_wp_p95_Nm": [round(float(np.percentile(np.abs(A["id_wp"][s]), 95)), 1), round(float(np.percentile(np.abs(B["id_wp"][s]), 95)), 1)],
            "id_wr_absmax_Nm": [round(float(np.abs(A["id_wr"][s]).max()), 1), round(float(np.abs(B["id_wr"][s]).max()), 1)],
            "com_margin_min_cm": [round(float(np.nanmin(A["com_margin"][s]) * 100), 1), round(float(np.nanmin(B["com_margin"][s]) * 100), 1)],
        }
    soft["segments [orig, cand]"] = seg
    soft["limit_penalty_per_step_raw [orig, cand]"] = [round(float(A["limit_pen"].mean() * 100), 1), round(float(B["limit_pen"].mean() * 100), 1)]
    soft["max_joint_acc_rad_s2 [orig, cand]"] = [round(float(A["jacc"].max())), round(float(B["jacc"].max()))]

    allok = all(v[0] for v in checks.values())
    print(f"== {a.cand}  (cap {a.cap} Nm)  ->  {'PASS' if allok else 'FAIL'}")
    for k, (ok, msg) in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}: {msg}")
    print(json.dumps(soft, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"pass": allok, "checks": {k: {"ok": v[0], "msg": v[1]} for k, v in checks.items()}, "soft": soft}, f, indent=1)
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
