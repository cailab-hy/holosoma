#!/usr/bin/env python3
"""Render representative GM teacher states (top row) and the reference at the same clip frame (bottom row).
usage: MUJOCO_GL=egl python -B render.py DIR
render_GM_side.png (side view) and render_GM_front.png (front-oblique, closer). Hand capsules green, other collision
capsules faint orange, floor grey."""
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

D = sys.argv[1]
XML = "/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
DEFAULT = np.zeros(29)
DEFAULT[[0, 6]] = -0.312
DEFAULT[[3, 9]] = 0.669
DEFAULT[[4, 10]] = -0.363
DEFAULT[[15, 22]] = 0.2
DEFAULT[16], DEFAULT[23] = 0.2, -0.2
DEFAULT[[18, 25]] = -0.3
r = np.load(f"{D}/cache/raw_GM.npz")
mj = np.load(f"{D}/cache/mj_GM.npz")
bz = np.load(f"{D}/cache/bias_GM.npz")
ref = np.load(f"{D}/cache/ref_X2.npz")
bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
n = len(mj["lean"])
fr = r["frame"][:n]
ks = r["kstep"][:n]
hc = mj["fd"][:, 0, :] < 0.005
fn = np.nansum(np.clip(mj["f_nnls"][..., 2], 0, None), 1)
tau = mj["tau_m"]

spec = mujoco.MjSpec.from_file(XML)
g = spec.worldbody.add_geom()
g.name = "floor"
g.type = mujoco.mjtGeom.mjGEOM_PLANE
g.size = [6, 6, 0.1]
g.rgba = [0.82, 0.84, 0.87, 1]
li = spec.worldbody.add_light()
li.pos = [0, 0, 4]
li.dir = [0, 0, -1]
li.diffuse = [0.6, 0.6, 0.6]
m = spec.compile()
d = mujoco.MjData(m)
for i in range(m.ngeom):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
    if m.geom_group[i] == 3:
        m.geom_rgba[i] = [0.1, 0.8, 0.1, 0.6] if "hand" in nm else [0, 0, 0, 0]
opt = mujoco.MjvOption()
opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
B = lambda n_: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n_)  # noqa: E731

# picks: the row closest to the segment medians (lean, hand force) with the typical contact pattern
spec_picks = [("hold1 (both hands planted)", (40, 50), "both"), ("rise1 onset (right hand pushes)", (61, 65), "right"),
              ("hold2 (both hands planted)", (265, 275), "both"), ("rise2 (hands lifted)", (298, 302), "none")]
picks = []
for lab, (lo, hi), pat in spec_picks:
    mm = np.flatnonzero((ks >= 30) & (fr >= lo) & (fr < hi) & (mj["id_valid"] == 1) & np.isfinite(mj["res0"]))
    pm = {"both": hc[mm].all(1), "right": hc[mm, 1] & ~hc[mm, 0], "none": ~hc[mm].any(1)}[pat]
    lean_med = np.median(mj["lean"][mm][pm])
    f_med = np.median(fn[mm][pm])
    cost = np.abs(mj["lean"][mm] - lean_med) / 3 + np.abs(fn[mm] - f_med) / 15 + 5 * (~pm)
    picks.append((lab, mm[np.argmin(cost)], lean_med, f_med))
W, H = 420, 440
ren = mujoco.Renderer(m, H, W)


def shot(view, label, color):
    mujoco.mj_forward(m, d)
    fx = d.xmat[B("pelvis")].reshape(3, 3)[:, 0]
    heading = np.degrees(np.arctan2(fx[1], fx[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    pel = d.xpos[B("pelvis")]
    if view == "side":
        cam.lookat[:] = [pel[0] + 0.15 * fx[0], pel[1] + 0.15 * fx[1], 0.45]
        cam.distance, cam.azimuth, cam.elevation = 2.0, heading + 90, -5
    else:
        cam.lookat[:] = [pel[0] + 0.3 * fx[0], pel[1] + 0.3 * fx[1], 0.3]
        cam.distance, cam.azimuth, cam.elevation = 1.6, heading + 150, -20
    ren.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(ren.render())
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 13 * k), line, fill=color)
    return img


log = []
for view in ("side", "front"):
    grid = Image.new("RGB", (W * len(picks), 2 * H), "white")
    for c, (lab, i, lm, fm) in enumerate(picks):
        f = int(fr[i])
        b = bz["bias"][bmap[int(r["eid"][i])]]
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = r["pp"][i], r["pq"][i], r["qo"][i] + DEFAULT + b
        txt = (f"GM teacher: {lab}\nframe {f} (row {i}), lean {mj['lean'][i]:.0f} deg (seg p50 {lm:.0f})\n"
               f"hand-floor gap L {1000*mj['fd'][i,0,0]:.0f} R {1000*mj['fd'][i,0,1]:.0f} mm, hand Fz ~{fn[i]:.0f} N (p50 {fm:.0f})\n"
               f"waist {np.degrees(mj['q'][i,13]):.1f} deg, cmd {tau[i,13]:.0f} Nm, static demand {mj['static_u'][i,1]:.0f} Nm\n"
               f"CoM-feet margin {100*mj['hullF'][i]:.1f} cm, pelvis z {100*r['pp'][i,2]:.0f} cm")
        grid.paste(shot(view, txt, (160, 0, 0)), (c * W, 0))
        if view == "side":
            log.append(txt.replace("\n", "; "))
        d.qpos[:7], d.qpos[7:] = r["ref_root"][f], r["ref_q"][f]
        rt = (f"reference frame {f}\nlean {ref['lean'][f]:.0f} deg, waist {np.degrees(r['ref_q'][f,13]):.1f} deg\n"
              f"hand low z L {100*ref['hz'][f,0]:.1f} R {100*ref['hz'][f,1]:.1f} cm, static demand {ref['static'][f]:.0f} Nm\n"
              f"CoM-feet margin {100*ref['hull'][f]:.1f} cm, pelvis z {100*ref['pelz'][f]:.0f} cm")
        grid.paste(shot(view, rt, (0, 0, 150)), (c * W, H))
    grid.save(f"{D}/render_GM_{view}.png")
print("\n".join(log))
