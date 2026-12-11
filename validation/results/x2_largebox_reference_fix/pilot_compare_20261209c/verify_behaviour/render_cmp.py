#!/usr/bin/env python3
"""Render representative HP teacher states (row 1), the X2 reference at the same clip frame (row 2) and a representative G1
teacher state at the same frame (row 3).   usage: MUJOCO_GL=egl python -B render_cmp.py DIR
render_HP_side.png (side view), render_HP_front.png (front-oblique, closer). Hand capsules green, floor grey.
Picks: settled late-40 % rows in a 4-frame window, closest to the window medians of (lean, pelvis z / L, waist pitch, hand z / L)."""
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

D = sys.argv[1]
C = f"{D}/cache"
R = "/home/cai/holosoma/src/holosoma/holosoma/data/robots"
DEF = np.zeros(29)
DEF[[0, 6]] = -0.312
DEF[[3, 9]] = 0.669
DEF[[4, 10]] = -0.363
DEF[[15, 22]] = 0.2
DEF[16], DEF[23] = 0.2, -0.2
DEF[[18, 25]] = -0.3


def load(tag, keys):
    z = np.load(f"{C}/{tag}.npz")
    return {k: z[k] for k in keys}


hp = load("raw_HP", ["pp", "pq", "frame", "kstep", "eid", "ref_q", "ref_root"])
hpm = load("mj_HP", ["q", "lean", "fd", "tau_m", "static_u", "id_u", "sc_min", "cats"])
hpp = load("post_HP", ["pelz", "handz", "waist", "knee", "hip", "hk_z"])
g1 = load("raw_G1", ["pp", "pq", "frame", "kstep", "ref_q", "ref_root"])
g1m = load("mj_G1", ["q", "lean"])
g1p = load("post_G1", ["pelz", "handz", "waist", "knee", "hip"])
n = len(hpm["lean"])
ng = len(g1m["lean"])
for k in ("pp", "pq", "frame", "kstep", "eid"):
    hp[k] = hp[k][:n]
for k in ("pp", "pq", "frame", "kstep"):
    g1[k] = g1[k][:ng]
k_ = np.load(f"{C}/hp_k.npz")["k"]


def build(xml):
    spec = mujoco.MjSpec.from_file(xml)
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
    for i in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if m.geom_group[i] == 3:
            m.geom_rgba[i] = [0.1, 0.8, 0.1, 0.6] if "hand" in nm else [0, 0, 0, 0]
    return m


MX, MG = build(f"{R}/x2/x2_ultra_29dof.xml"), build(f"{R}/g1/g1_29dof.xml")
DX, DG = mujoco.MjData(MX), mujoco.MjData(MG)
opt = mujoco.MjvOption()
opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
W, H = 400, 420
RX, RG = mujoco.Renderer(MX, H, W), mujoco.Renderer(MG, H, W)
bz = np.load(f"{C}/bias_HP.npz")
bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))


def pick(fr, ks, feats, lo, hi, extra=None):
    m = (ks >= 30) & (fr >= lo) & (fr < hi)
    if extra is not None:
        m &= extra
    idx = np.flatnonzero(m)
    cost = np.zeros(len(idx))
    for x, s in feats:
        cost += np.abs(x[idx] - np.median(x[idx])) / s
    return idx[np.argmin(cost)]


def shot(m, d, ren, view, label, color):
    mujoco.mj_forward(m, d)
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    fx = d.xmat[fl].reshape(3, 3)[:, 0]
    heading = np.degrees(np.arctan2(fx[1], fx[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    p = d.xpos[pel]
    if view == "side":
        cam.lookat[:] = [p[0] + 0.1 * fx[0], p[1] + 0.1 * fx[1], 0.45]
        cam.distance, cam.azimuth, cam.elevation = 2.0, heading + 90, -5
    else:
        cam.lookat[:] = [p[0] + 0.25 * fx[0], p[1] + 0.25 * fx[1], 0.3]
        cam.distance, cam.azimuth, cam.elevation = 1.5, heading + 150, -20
    ren.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(ren.render())
    dr = ImageDraw.Draw(img)
    for k, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 13 * k), line, fill=color)
    return img


hp_feats = [(hpm["lean"], 4.0), (hpp["pelz"], 0.03), (np.degrees(hpm["q"][:, 13]), 3.0), (hpp["handz"], 0.03)]
g1_feats = [(g1m["lean"], 4.0), (g1p["pelz"], 0.03), (np.degrees(g1m["q"][:, 14]), 3.0), (g1p["handz"], 0.03)]
picks = [("hold1", 43, 47, None), ("hold1 at the waist stop", 43, 47, hpm["q"][:, 13] >= 0.305), ("rise1", 68, 72, None),
         ("hold2", 268, 272, None), ("rise2", 296, 300, None)]
CATS = list(hpm["cats"])
log = []
for view in ("side", "front"):
    grid = Image.new("RGB", (W * len(picks), 3 * H), "white")
    for c, (lab, lo, hi, ex) in enumerate(picks):
        i = pick(hp["frame"], hp["kstep"], hp_feats, lo, hi, ex)
        f = int(hp["frame"][i])
        b = bz["bias"][bmap[int(hp["eid"][i])]]
        DX.qpos[:3], DX.qpos[3:7], DX.qpos[7:] = hp["pp"][i], hp["pq"][i], hpm["q"][i]
        selfc = [CATS[j] for j in np.flatnonzero(np.isfinite(hpm["sc_min"][i])) if CATS[j] != "structural"]
        txt = (f"HP teacher: {lab}, frame {f}\nlean {hpm['lean'][i]:.0f}, pelvis z/L {hpp['pelz'][i]:.2f}, hand z/L {hpp['handz'][i]:.2f}\n"
               f"knee {hpp['knee'][i]:.0f}, hip {hpp['hip'][i]:.0f}, waist {np.degrees(hpm['q'][i,13]):.1f} deg (stop 18.0)\n"
               f"waist cmd {hpm['tau_m'][i,13]:.0f} Nm, static {hpm['static_u'][i,1]:.0f}, ID {hpm['id_u'][i,1]:.0f}\n"
               f"hand-floor L {100*hpm['fd'][i,0,0]:.1f} R {100*hpm['fd'][i,0,1]:.1f} cm, sim contacts k {k_[i]:.0f}\n"
               f"self <5mm: {', '.join(selfc) if selfc else 'none'}")
        grid.paste(shot(MX, DX, RX, view, txt, (160, 0, 0)), (c * W, 0))
        if view == "side":
            log.append(txt.replace("\n", "; "))
        DX.qpos[:7], DX.qpos[7:] = hp["ref_root"][f], hp["ref_q"][f]
        grid.paste(shot(MX, DX, RX, view, f"X2 reference frame {f}", (0, 0, 150)), (c * W, H))
        j = pick(g1["frame"], g1["kstep"], g1_feats, lo, hi)
        fg = int(g1["frame"][j])
        DG.qpos[:3], DG.qpos[3:7], DG.qpos[7:] = g1["pp"][j], g1["pq"][j], g1m["q"][j]
        tg = (f"G1 teacher (late 40 %): frame {fg}\nlean {g1m['lean'][j]:.0f}, pelvis z/L {g1p['pelz'][j]:.2f}, hand z/L {g1p['handz'][j]:.2f}\n"
              f"knee {g1p['knee'][j]:.0f}, hip {g1p['hip'][j]:.0f}, waist {np.degrees(g1m['q'][j,14]):.1f} deg (stop 29.8)")
        grid.paste(shot(MG, DG, RG, view, tg, (0, 110, 0)), (c * W, 2 * H))
        if view == "side":
            log.append("   " + tg.replace("\n", "; "))
    grid.save(f"{D}/render_HP_{view}.png")
print("\n".join(log))
open(f"{D}/out_render.txt", "w").write("\n".join(log) + "\n")
