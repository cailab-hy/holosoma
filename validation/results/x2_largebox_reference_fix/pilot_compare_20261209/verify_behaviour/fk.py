#!/usr/bin/env python3
"""MuJoCo stage (hsretargeting python): FK checks, contacts/proximity, static + inverse-dynamics waist load, renders.
usage: MUJOCO_GL=egl python -B fk.py DIR
"""
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

D = sys.argv[1]
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
DT = 0.02
NAMES = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
         "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
         "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
         "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
         "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint", "right_shoulder_pitch_joint",
         "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_yaw_joint",
         "right_wrist_pitch_joint", "right_wrist_roll_joint"]
TRACK = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
         "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
         "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link"]
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "desc2": (210, 255), "hold2": (255, 285), "rise2": (285, 324)}


def build():
    spec = mujoco.MjSpec.from_file(XML)
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    g.rgba = [0.80, 0.82, 0.85, 1]
    l = spec.worldbody.add_light()
    l.pos = [0, 0, 4]
    l.dir = [0, 0, -1]
    l.diffuse = [0.6, 0.6, 0.6]
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    m.dof_damping[:] = 0
    m.dof_frictionloss[:] = 0
    return m


m = build()
d = mujoco.MjData(m)
J, B, G = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
QA = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, J, n)] for n in NAMES])
VA = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, J, n)] for n in NAMES])
assert list(QA) == list(range(7, 36)), QA
WP, WR = VA[13], VA[14]
TB = [mujoco.mj_name2id(m, B, n) for n in TRACK]
TORSO = mujoco.mj_name2id(m, B, "torso_link")
gid = lambda n: mujoco.mj_name2id(m, G, n)
FLOOR = gid("floor")
ARM = {s: [gid(f"{s}_shoulder_yaw_collision"), gid(f"{s}_elbow_collision"), gid(f"{s}_wrist_pitch_collision"), gid(f"{s}_hand_collision")] for s in ("left", "right")}
FORE = {s: ARM[s][1:] for s in ARM}
HAND = {s: [ARM[s][3]] for s in ARM}
LEG = [g for g in range(m.ngeom) if any(k in (mujoco.mj_id2name(m, G, g) or "") for k in ("hip_collision", "thigh", "shin", "brace", "foot"))]
HEAD = gid("head_collision")
PEL = gid("pelvis_collision")
FOOT = {s: [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, G, g) or "").startswith(f"{s}_foot")] for s in ("left", "right")}
ft = np.zeros(6)


def dist(a, b, dmax=0.3):
    return min(mujoco.mj_geomDistance(m, d, i, j, dmax, ft) for i in a for j in b)


def lowest(g):
    p, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return p[2] - abs(R[2, 2]) * s[1] - s[0]
    return p[2] - m.geom_rbound[g]


def set_q(pp, pq, q):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = pp, pq, q


def qvel_of(pq, v, w, qd):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, pq)
    return np.r_[R.reshape(3, 3) @ v, w, qd]


def run(tag):
    S = dict(np.load(f"{D}/cache/samples_{tag}.npz"))
    n = len(S["rows"])
    out = {k: np.full(n, np.nan) for k in (
        "fk_rot", "fk_pos_max", "load_p", "load_r", "id_p", "id_r", "head_c", "head_lo", "hand_floor", "fore_floor",
        "arm_leg", "hand_leg", "arm_pelvis", "foot_lo", "foot_hi", "lean_fk", "P", "Dm", "wp")}
    for i in range(n):
        # pre-step state: FK check, static load, proximity
        set_q(S["pp0"][i], S["pq0"][i], S["q0"][i])
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        Rt = d.xmat[TORSO].reshape(3, 3)
        dR = Rt.T @ S["Rt0"][i]
        out["fk_rot"][i] = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        rel = (d.xpos[TB] - d.xpos[TORSO]) @ Rt
        out["fk_pos_max"][i] = np.linalg.norm(rel - S["bp0"][i], axis=1).max()
        out["load_p"][i] = d.qfrc_inverse[WP]
        out["load_r"][i] = d.qfrc_inverse[WR]
        out["lean_fk"][i] = np.degrees(np.arccos(np.clip(Rt[2, 2], -1, 1)))
        out["wp"][i] = d.qpos[QA[13]]
        out["head_c"][i] = d.geom_xpos[HEAD][2]
        out["head_lo"][i] = lowest(HEAD)
        out["hand_floor"][i] = dist(HAND["left"] + HAND["right"], [FLOOR])
        out["fore_floor"][i] = dist(FORE["left"] + FORE["right"], [FLOOR])
        out["arm_leg"][i] = dist(ARM["left"] + ARM["right"], LEG)
        out["hand_leg"][i] = dist(HAND["left"] + HAND["right"], LEG)
        out["arm_pelvis"][i] = dist(ARM["left"] + ARM["right"], [PEL])
        fl = [min(lowest(g) for g in FOOT[s]) for s in FOOT]
        out["foot_lo"][i], out["foot_hi"][i] = min(fl), max(fl)
        # interval-mean inverse dynamics at the midpoint state
        pq = S["pq0"][i] + S["pq1"][i]
        pq /= np.linalg.norm(pq)
        set_q(0.5 * (S["pp0"][i] + S["pp1"][i]), pq, 0.5 * (S["q0"][i] + S["q1"][i]))
        v0 = qvel_of(S["pq0"][i], S["v0"][i], S["w0"][i], S["qd0"][i])
        v1 = qvel_of(S["pq1"][i], S["v1"][i], S["w1"][i], S["qd1"][i])
        d.qvel[:] = 0.5 * (v0 + v1)
        d.qacc[:] = (v1 - v0) / DT
        mujoco.mj_inverse(m, d)
        out["id_p"][i] = d.qfrc_inverse[WP]
        out["id_r"][i] = d.qfrc_inverse[WR]
        # PD decomposition of the commanded torque (substep mean, rows without clipping)
        out["Dm"][i] = 5.0 * (S["qd0"][i, 13] + 0.375 * (S["qd1"][i, 13] - S["qd0"][i, 13]))
        out["P"][i] = S["tau_pm"][i] + out["Dm"][i]
    np.savez(f"{D}/cache/fk_{tag}.npz", **out)
    return S, out


def pct(x, p=(10, 50, 90), f="{:6.1f}"):
    return "/".join(f.format(v) for v in np.percentile(x, p)) if len(x) else "n/a"


R = {}
for tag in ("W48", "CAP"):
    S, o = run(tag)
    R[tag] = (S, o)
    sm = S["is_sample"]
    print(f"===== {tag}: {sm.sum()} sampled states (+{(~sm).sum()} full-run rows)")
    print(f"[fk check] torso orientation FK vs reconstruction: p99 {np.percentile(o['fk_rot'], 99):.3f} deg; tracked-body positions in the torso frame"
          f" FK (joints = obs + nominal default, waist bias-free) vs observation: p50 {100*np.median(o['fk_pos_max']):.2f} cm p99 {100*np.percentile(o['fk_pos_max'], 99):.2f} cm"
          f"; lean FK vs extract p99 |diff| {np.percentile(np.abs(o['lean_fk'] - S['lean']), 99):.3f} deg")
    print(f"[floor] foot lowest point over all sampled states p1/50/99 {pct(100*o['foot_lo'][sm], (1, 50, 99), '{:5.2f}')} cm (floor at z=0 if ~0)")
    print("seg    n    | static load p10/50/90 Nm | ID (interval mean) p10/50/90 | cmd substep-mean p10/50/90 | cmd-static p10/50/90 | cmd-ID p10/50/90 |"
          " hand-floor p1/10/50 cm | forearm-floor p1/50 | arm-leg p1/10/50 cm | contact% hand-floor/fore-floor/arm-leg | head ctr p50 cm | roll load/ID p50 |load|")
    for s, (lo, hi) in SEG.items():
        mm = sm & (S["frame"] >= lo) & (S["frame"] < hi)
        if mm.sum() == 0:
            continue
        cm = S["tau_pm"][mm]
        print(f"{s:6s} {mm.sum():4d} | {pct(o['load_p'][mm])} | {pct(o['id_p'][mm])} | {pct(cm)} | {pct(cm - o['load_p'][mm])} | {pct(cm - o['id_p'][mm])} |"
              f" {pct(100*o['hand_floor'][mm], (1, 10, 50), '{:5.1f}')} | {pct(100*o['fore_floor'][mm], (1, 50), '{:5.1f}')} | {pct(100*o['arm_leg'][mm], (1, 10, 50), '{:5.1f}')} |"
              f" {100*np.mean(o['hand_floor'][mm] < 0.005):4.1f}/{100*np.mean(o['fore_floor'][mm] < 0.005):4.1f}/{100*np.mean(o['arm_leg'][mm] < 0.005):4.1f} |"
              f" {100*np.median(o['head_c'][mm]):5.1f} | {np.median(np.abs(o['load_r'][mm])):4.1f}/{np.median(np.abs(o['id_r'][mm])):4.1f}")
    # consistency of commanded vs required torque, split by waist at/near the forward stop
    hm = sm & (((S["frame"] >= 30) & (S["frame"] < 105)) | ((S["frame"] >= 255) & (S["frame"] < 324)))
    for nm, cond in (("waist < 17 deg", o["wp"] < 0.297), ("waist >= 17 deg (at/near stop)", o["wp"] >= 0.297)):
        mm = hm & cond
        if mm.sum() > 5:
            c = np.corrcoef(S["tau_pm"][mm], o["id_p"][mm])[0, 1]
            print(f"[consistency holds+rises, {nm}] n {mm.sum()}: corr(cmd, ID) {c:.3f}; median cmd {np.median(S['tau_pm'][mm]):.1f} ID {np.median(o['id_p'][mm]):.1f} "
                  f"static {np.median(o['load_p'][mm]):.1f} Nm; |cmd-ID| p50 {np.median(np.abs(S['tau_pm'][mm]-o['id_p'][mm])):.1f} p90 {np.percentile(np.abs(S['tau_pm'][mm]-o['id_p'][mm]), 90):.1f}")
    # does the sim really apply > 24 Nm?  rows with required ID torque beyond -24 and waist off the stop
    mm = hm & (o["wp"] < 0.29)
    big = mm & (o["id_p"] < -24)
    print(f"[>24 applied] holds+rises, waist off the stop: required (ID) torque < -24 Nm in {100*big.sum()/max(mm.sum(),1):.1f}% of rows, < -36 in "
          f"{100*np.mean(o['id_p'][mm] < -36):.1f}%; ID p1 {np.percentile(o['id_p'][mm], 1):.1f} Nm")
    # per-run gain fit: ID = s_p * P - s_d * D on unclipped rows
    if (~sm).any() or tag == "W48":
        for r in np.unique(S["run_id"][S["run_id"] >= 0]):
            mm = (S["run_id"] == r) & (np.abs(S["tau_p0"]) < 47.5) & (np.abs(S["tau_pm"]) < 47.5) & (o["wp"] < 0.29) & (o["hand_floor"] > 0.01)
            A = np.c_[o["P"][mm], -o["Dm"][mm], np.ones(mm.sum())]
            sol, *_ = np.linalg.lstsq(A, o["id_p"][mm], rcond=None)
            res = o["id_p"][mm] - A @ sol
            print(f"[gain fit] run {r}: n {mm.sum()}, ID = {sol[0]:.3f} * P - {sol[1]:.3f} * D + {sol[2]:+.2f} Nm (expect kp, kd scale in [0.9, 1.1]); residual std {res.std():.2f} Nm,"
                  f" R2 {1 - res.var() / o['id_p'][mm].var():.3f}")
        mm = (S["run_id"] >= 0) & (np.abs(S["tau_pm"]) < 47.5) & (o["wp"] < 0.29)
        if mm.any():
            print(f"[gain fit] all run rows: corr(cmd substep-mean, ID) {np.corrcoef(S['tau_pm'][mm], o['id_p'][mm])[0,1]:.3f}, median cmd-ID {np.median(S['tau_pm'][mm]-o['id_p'][mm]):+.2f} Nm")

# ---------------- renders: W48 robot state (top) and the reference at the same frame (bottom)
S, o = R["W48"]
sm = S["is_sample"]
picks = []
for lab, (lo, hi), tgt_lean in (("hold1", (42, 48), None), ("rise1 lag", (72, 76), None), ("hold2", (270, 276), None), ("rise2", (300, 305), None)):
    mm = np.flatnonzero(sm & (S["frame"] >= lo) & (S["frame"] < hi))
    med = np.median(S["lean"][mm])
    j = mm[np.argmin(np.abs(S["lean"][mm] - med) + 0.02 * np.abs(S["tau_pm"][mm] - np.median(S["tau_pm"][mm])))]
    picks.append((lab, j))
# plus the deepest-lean hold2 state (tail check)
mm = np.flatnonzero(sm & (S["frame"] >= 255) & (S["frame"] < 285))
picks.append(("hold2 p97 lean", mm[np.argmin(np.abs(S["lean"][mm] - np.percentile(S["lean"][mm], 97)))]))
W, H = 420, 400
ren = mujoco.Renderer(m, H, W)
bn = list(S["ref_body_names"])


def render(label, color, az_from_feet=True):
    mujoco.mj_forward(m, d)
    fx = np.mean([d.xmat[mujoco.mj_name2id(m, B, b)].reshape(3, 3)[:, 0] for b in ("left_ankle_roll_link", "right_ankle_roll_link")], axis=0)
    heading = np.degrees(np.arctan2(fx[1], fx[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    pel = d.xpos[mujoco.mj_name2id(m, B, "pelvis")]
    cam.lookat[:] = [pel[0], pel[1], 0.5]
    cam.distance = 2.1
    cam.azimuth = heading + 90
    cam.elevation = -6
    ren.update_scene(d, camera=cam)
    img = Image.fromarray(ren.render())
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 13 * k), line, fill=color)
    return img


grid = Image.new("RGB", (W * len(picks), 2 * H), "white")
for c, (lab, j) in enumerate(picks):
    fr = int(S["frame"][j])
    set_q(S["pp0"][j], S["pq0"][j], S["q0"][j])
    top = render(f"W48 teacher, {lab}, frame {fr}\nlean {S['lean'][j]:.0f} deg, waist pitch {np.degrees(S['q0'][j,13]):.1f} deg\n"
                 f"cmd waist torque {S['tau_pm'][j]:.0f} Nm (static load {o['load_p'][j]:.0f})\nhand-floor {100*o['hand_floor'][j]:.0f} cm, head {100*o['head_c'][j]:.0f} cm",
                 (170, 0, 0))
    rr = S["ref_root"][fr]
    set_q(rr[:3], rr[3:7], S["ref_q"][fr])
    mujoco.mj_forward(m, d)
    tz = d.xmat[TORSO].reshape(3, 3)[2, 2]
    # check ref FK vs clip torso position (quaternion order)
    e = np.linalg.norm(d.xpos[TORSO] - S["ref_body_pos"][fr, bn.index("torso_link")])
    bot = render(f"reference frame {fr}\nlean {np.degrees(np.arccos(tz)):.0f} deg, waist pitch {np.degrees(S['ref_q'][fr,13]):.1f} deg\n"
                 f"(ref FK torso pos err {1000*e:.1f} mm)", (0, 0, 150))
    grid.paste(top, (c * W, 0))
    grid.paste(bot, (c * W, H))
    print(f"[render] {lab}: row {int(S['rows'][j])} frame {fr} lean {S['lean'][j]:.1f} waist {np.degrees(S['q0'][j,13]):.1f} deg cmd {S['tau_pm'][j]:.1f} static {o['load_p'][j]:.1f} "
          f"ID {o['id_p'][j]:.1f} hand-floor {100*o['hand_floor'][j]:.1f} cm arm-leg {100*o['arm_leg'][j]:.1f} cm head {100*o['head_c'][j]:.1f} cm; ref FK torso err {1000*e:.2f} mm")
grid.save(f"{D}/render_W48_stoops.png")
print("saved", f"{D}/render_W48_stoops.png")
