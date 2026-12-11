#!/usr/bin/env python3
"""Render representative THX states (top) and the reference at the same frame (bottom).
usage: MUJOCO_GL=egl python -B render.py DIR
Side view (render_THX_side.png) and a front-oblique close view of the hands (render_THX_hands.png).
Hand (green) and thigh / shin (orange) collision capsules drawn semi-transparent over the meshes."""
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

D = sys.argv[1]
sys.argv = ["mjfeat.py", "THX", D]
exec(open(f"{D}/mjfeat.py").read().split("if __name__")[0])  # noqa: S102

r = np.load(f"{D}/cache/raw_THX.npz")
mj = np.load(f"{D}/cache/mj_THX.npz")
bz = np.load(f"{D}/cache/bias_THX.npz")
bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
fr = r["frame"]
dmin = np.minimum(mj["d_thigh"], mj["d_shin"])
fn = np.nansum(np.clip(mj["fn_nnls"], 0, None), 1)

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
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
    if m.geom_group[i] == 3:
        if "hand" in n:
            m.geom_rgba[i] = [0.1, 0.8, 0.1, 0.55]
        elif "thigh" in n or "shin" in n:
            m.geom_rgba[i] = [1.0, 0.5, 0.0, 0.35]
        else:
            m.geom_rgba[i] = [0, 0, 0, 0]
opt = mujoco.MjvOption()
opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731

picks = []
for lab, (lo, hi) in (("hold1", (40, 50)), ("rise1", (72, 78)), ("hold2", (265, 275)), ("rise2", (300, 306))):
    mm = np.flatnonzero((r["kstep"] >= 30) & (fr >= lo) & (fr < hi) & (mj["id_valid"] == 1) & np.isfinite(mj["res0"]))
    lean_med, fn_med = np.median(mj["lean"][mm]), np.median(fn[mm])
    both = (dmin[mm] < 0.005).all(1)
    cost = np.abs(mj["lean"][mm] - lean_med) / 3 + np.abs(fn[mm] - fn_med) / 15 + 2 * (~both)
    picks.append((lab, mm[np.argmin(cost)], lean_med, fn_med))
W, H = 400, 420
ren = mujoco.Renderer(m, H, W)


def shot(view, label, color):
    mujoco.mj_forward(m, d)
    fx = d.xmat[B("pelvis")].reshape(3, 3)[:, 0]
    heading = np.degrees(np.arctan2(fx[1], fx[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    pel = d.xpos[B("pelvis")]
    if view == "side":
        cam.lookat[:] = [pel[0], pel[1], 0.55]
        cam.distance, cam.azimuth, cam.elevation = 2.0, heading + 90, -8
    else:
        kn = 0.5 * (d.xpos[B("left_knee_link")] + d.xpos[B("right_knee_link")])
        cam.lookat[:] = [kn[0], kn[1], kn[2] + 0.1]
        cam.distance, cam.azimuth, cam.elevation = 1.05, heading + 155, -28
    ren.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(ren.render())
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 13 * k), line, fill=color)
    return img


log = []
for view in ("side", "hands"):
    grid = Image.new("RGB", (W * len(picks), 2 * H), "white")
    for c, (lab, i, lm, fm) in enumerate(picks):
        f = int(fr[i])
        b = bz["bias"][bmap[int(r["eid"][i])]]
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = r["pp"][i], r["pq"][i], r["qo"][i] + DEFAULT + b
        txt = (f"THX teacher, {lab}, frame {f} (row {i})\nlean {mj['lean'][i]:.0f} deg (seg p50 {lm:.0f}), waist {np.degrees(mj['q'][i,13]):.1f} deg\n"
               f"hand gap L {1000*dmin[i,0]:.1f} R {1000*dmin[i,1]:.1f} mm, hand force ~{fn[i]:.0f} N (p50 {fm:.0f})\n"
               f"waist cmd {mj['tau_m'][i,13]:.0f} Nm, static demand {mj['static_u'][i,1]:.0f}\n"
               f"wrist p/r cmd L {mj['tau_m'][i,20]:+.1f}/{mj['tau_m'][i,21]:+.1f} R {mj['tau_m'][i,27]:+.1f}/{mj['tau_m'][i,28]:+.1f} Nm")
        grid.paste(shot(view, txt, (160, 0, 0)), (c * W, 0))
        if view == "side":
            log.append(txt.replace("\n", "; "))
        d.qpos[:7], d.qpos[7:] = r["ref_root"][f], r["ref_q"][f]
        rt = (f"reference frame {f}\nlean {mj['ref_lean'][f]:.0f} deg, waist {np.degrees(r['ref_q'][f,13]):.1f} deg\n"
              f"hand gap L {1000*mj['ref_d_thigh'][f,0]:.1f} R {1000*mj['ref_d_thigh'][f,1]:.1f} mm, static demand {mj['ref_static_u'][f,1]:.0f} Nm")
        grid.paste(shot(view, rt, (0, 0, 150)), (c * W, H))
    grid.save(f"{D}/render_THX_{view}.png")
print("\n".join(log))
