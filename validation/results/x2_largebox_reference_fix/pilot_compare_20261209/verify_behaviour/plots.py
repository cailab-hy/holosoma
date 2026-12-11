#!/usr/bin/env python3
"""Time series of W48 full runs + re-rendered stoop states (hsretargeting python).  MUJOCO_GL=egl python -B plots.py DIR"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

D = sys.argv[1]
S = dict(np.load(f"{D}/cache/samples_W48.npz"))
o = dict(np.load(f"{D}/cache/fk_W48.npz"))
DT = 0.02
mo_lean = None

# reference lean per frame via torso quat
bn = list(S["ref_body_names"])
q = S["ref_body_quat"][:, bn.index("torso_link")]
w, x, y, z = q.T
ref_lean = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def longest(xx):
    best = cur = 0
    for v in xx:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * DT


runs = np.unique(S["run_id"][S["run_id"] >= 0])
print("per-stoop seconds above threshold in the 6 W48 full runs (cmd = substep-mean commanded; static = gravity only; ID = interval inverse dynamics)")
for r in runs:
    mm = np.flatnonzero(S["run_id"] == r)
    f = S["frame"][mm]
    line = []
    for nm, (lo, hi) in (("s1", (0, 105)), ("s2", (210, 324))):
        k = (f >= lo) & (f < hi)
        parts = []
        for lab, v in (("cmd", S["tau_pm"][mm][k]), ("static", o["load_p"][mm][k]), ("ID", o["id_p"][mm][k])):
            parts.append(f"{lab} >24 {np.sum(np.abs(v) > 24)*DT:.2f}s(run {longest(np.abs(v) > 24):.2f}) >36 {np.sum(np.abs(v) > 36)*DT:.2f}s(run {longest(np.abs(v) > 36):.2f})")
        line.append(f"{nm}: " + ", ".join(parts))
    print(f"  run {r}: " + " | ".join(line))

fig, ax = plt.subplots(3, 2, figsize=(14, 9), sharex="col")
for c, r in enumerate(runs[:2]):
    mm = np.flatnonzero(S["run_id"] == r)
    f = S["frame"][mm]
    tsec = f * DT
    ax[0, c].plot(tsec, S["lean"][mm], label="robot trunk lean")
    ax[0, c].plot(tsec, ref_lean[f], "--", label="reference")
    ax[0, c].set_ylabel("lean (deg)")
    ax[0, c].legend(loc="upper right")
    ax[0, c].set_title(f"W48 full run {r} (episode {int(S['eid'][mm][0])})")
    ax[1, c].plot(tsec, np.degrees(S["q0"][mm, 13]), label="waist pitch q (bias-free)")
    ax[1, c].axhline(18.0, color="k", lw=0.8, ls=":")
    ax[1, c].axhline(-18.0, color="k", lw=0.8, ls=":")
    ax[1, c].plot(tsec, np.degrees(S["ref_q"][f, 13]), "--", label="reference waist pitch")
    ax[1, c].set_ylabel("deg")
    ax[1, c].legend(loc="upper right")
    ax[2, c].plot(tsec, S["tau_pm"][mm], lw=0.9, label="commanded (substep mean)")
    ax[2, c].plot(tsec, np.convolve(S["tau_pm"][mm], np.ones(5) / 5, mode="same"), lw=1.6, label="commanded, 100 ms mean")
    ax[2, c].plot(tsec, o["load_p"][mm], lw=1.2, label="static gravity load")
    for th in (-24, -36, -48):
        ax[2, c].axhline(th, color="k", lw=0.7, ls=":")
    ax[2, c].set_ylabel("waist pitch torque (Nm)")
    ax[2, c].set_xlabel("clip time (s)")
    ax[2, c].legend(loc="lower right", fontsize=8)
    for a in ax[:, c]:
        for lo, hi in ((0.6, 1.2), (5.1, 5.7)):
            a.axvspan(lo, hi, color="0.9", zorder=0)
fig.tight_layout()
fig.savefig(f"{D}/timeseries_W48_fullruns.png", dpi=90)
print("saved timeseries")

# ---------- improved renders
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
spec = mujoco.MjSpec.from_file(XML)
g = spec.worldbody.add_geom()
g.type = mujoco.mjtGeom.mjGEOM_PLANE
g.size = [6, 6, 0.1]
g.rgba = [0.78, 0.80, 0.83, 1]
l = spec.worldbody.add_light()
l.pos = [0, -1, 3]
l.dir = [0, 0.3, -1]
l.diffuse = [0.7, 0.7, 0.7]
m = spec.compile()
d = mujoco.MjData(m)
B = mujoco.mjtObj.mjOBJ_BODY
TORSO = mujoco.mj_name2id(m, B, "torso_link")
PEL = mujoco.mj_name2id(m, B, "pelvis")
sm = S["is_sample"]
picks = []
for lab, (lo, hi) in (("hold1", (42, 48)), ("rise1 (lagging)", (72, 76)), ("hold2", (270, 276))):
    mm = np.flatnonzero(sm & (S["frame"] >= lo) & (S["frame"] < hi))
    j = mm[np.argmin(np.abs(S["lean"][mm] - np.median(S["lean"][mm])) + 0.02 * np.abs(S["tau_pm"][mm] - np.median(S["tau_pm"][mm])))]
    picks.append((lab, j))
mm = np.flatnonzero(sm & (S["frame"] >= 255) & (S["frame"] < 285))
picks.append(("hold2, 97th-pct lean", mm[np.argmin(np.abs(S["lean"][mm] - np.percentile(S["lean"][mm], 97)))]))
W, H = 460, 430
ren = mujoco.Renderer(m, H, W)
try:
    font = ImageFont.load_default(size=15)
except TypeError:
    font = ImageFont.load_default()


def shot(label, color, heading):
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    pel = d.xpos[PEL]
    cam.lookat[:] = [pel[0], pel[1], 0.42]
    cam.distance = 1.75
    cam.azimuth = heading + 90
    cam.elevation = -4
    ren.update_scene(d, camera=cam)
    img = Image.fromarray(ren.render())
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 17 * k), line, fill=color, font=font)
    return img


def heading_of():
    mujoco.mj_forward(m, d)
    fx = np.mean([d.xmat[mujoco.mj_name2id(m, B, b)].reshape(3, 3)[:, 0] for b in ("left_ankle_roll_link", "right_ankle_roll_link")], axis=0)
    return np.degrees(np.arctan2(fx[1], fx[0]))


grid = Image.new("RGB", (W * len(picks), 2 * H), "white")
for c, (lab, j) in enumerate(picks):
    fr = int(S["frame"][j])
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = S["pp0"][j], S["pq0"][j], S["q0"][j]
    hd = heading_of()
    top = shot(f"W48 teacher: {lab}, frame {fr}\nlean {S['lean'][j]:.0f} deg, waist pitch {np.degrees(S['q0'][j,13]):.1f} deg\n"
               f"cmd waist torque {S['tau_pm'][j]:.0f} Nm, static load {o['load_p'][j]:.0f}\nhand-floor {100*o['hand_floor'][j]:.0f} cm, arm-leg {100*o['arm_leg'][j]:.0f} cm, head {100*o['head_c'][j]:.0f} cm",
               (170, 0, 0), hd)
    rr = S["ref_root"][fr]
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rr[:3], rr[3:7], S["ref_q"][fr]
    hd2 = heading_of()
    mujoco.mj_forward(m, d)
    bot = shot(f"reference (orig_fixed) frame {fr}\nlean {ref_lean[fr]:.0f} deg, waist pitch {np.degrees(S['ref_q'][fr,13]):.1f} deg", (0, 0, 150), hd2)
    grid.paste(top, (c * W, 0))
    grid.paste(bot, (c * W, H))
grid.save(f"{D}/render_W48_stoops_side.png")
print("saved renders", [(lab, int(S["rows"][j]), int(S["frame"][j])) for lab, j in picks])
