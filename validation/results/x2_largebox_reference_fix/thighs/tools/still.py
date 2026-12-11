"""Render stills of single configurations: visual mesh (conversion MJCF) and collision capsules (training MJCF)."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_largebox_reference_fix")
import render_reference_video as RV

_cache = {}

def model(kind):
    if kind in _cache:
        return _cache[kind]
    if kind == "vis":
        m = RV.render_model("x2")
    else:
        spec = mujoco.MjSpec.from_file("/home/cai/holosoma/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml")
        for p in list(spec.pairs): spec.delete(p)
        for e in list(spec.excludes): spec.delete(e)
        for g in list(spec.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE: spec.delete(g)
        spec.worldbody.add_geom(name="vf", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.3, 0.32, 0.35, 1], contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = 1200, 1200
    _cache[kind] = m
    return m

def render(q, kind="vis", az_off=-90.0, W=420, H=440, dist=2.0, elev=-8.0, label=None, lookz=0.45):
    m = model(kind)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    if kind == "col":
        opt.geomgroup[:] = 0
        opt.geomgroup[3] = 1
        opt.geomgroup[0] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [q[0], q[1], lookz]
    cam.distance = dist
    cam.azimuth = RV.yaw_of(q[3:7]) + az_off
    cam.elevation = elev
    r.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(np.asarray(r.render()).copy())
    r.close()
    if label:
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, W, 16], fill=(255, 255, 255))
        dr.text((4, 2), label, fill=(0, 0, 0), font=ImageFont.load_default())
    return img

def grid(imgs, ncol):
    W, H = imgs[0].size
    nrow = (len(imgs) + ncol - 1) // ncol
    out = Image.new("RGB", (W * ncol, H * nrow), (255, 255, 255))
    for i, im in enumerate(imgs):
        out.paste(im, ((i % ncol) * W, (i // ncol) * H))
    return out
