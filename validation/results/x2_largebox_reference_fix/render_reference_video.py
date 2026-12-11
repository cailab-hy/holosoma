#!/usr/bin/env python3
"""Side-by-side video of the largebox references: G1 | X2 original | X2 cap24 | X2 cap22 | X2 cap20.

Side view, the camera follows each robot's pelvis (x, y) at a fixed height and keeps the azimuth of frame 0; same
distance for every panel, so the G1 / X2 sizes compare directly. Each panel shows the frame, trunk lean, static
waist-pitch load and the lowest arm geom above the floor (from compare_g1_reference.analyse, training MJCFs).
Real time (50 fps). Needs MUJOCO_GL=egl and an ffmpeg binary (default: the hssim environment's).

usage (retargeting python, repo root):
  python validation/results/x2_largebox_reference_fix/render_reference_video.py [OUT.mp4] [--slow 2]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_g1_reference as C  # noqa: E402

RENDER_XML = {"g1": "src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml",
              "x2": "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml"}
FFMPEG = "/home/cai/.holosoma_deps/miniconda3/envs/hssim/bin/ffmpeg"
W, H, HEAD = 340, 440, 52
SEGMENTS = ((0, 105, "stoop 1"), (105, 210, "carry"), (210, 325, "stoop 2"))


def render_model(robot):
    spec = mujoco.MjSpec.from_file(RENDER_XML[robot])
    for p in list(spec.pairs):
        spec.delete(p)
    for e in list(spec.excludes):
        spec.delete(e)
    for g in list(spec.geoms):  # the models' own floors differ (and would z-fight with the one added below)
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)
    tex = spec.add_texture(name="grid_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.32, 0.34, 0.37], rgb2=[0.26, 0.28, 0.31], width=512, height=512)
    mat = spec.add_material(name="grid_mat", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.worldbody.add_geom(name="video_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], material="grid_mat",
                            contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    return m


def yaw_of(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(HERE / "largebox_reference_g1_x2_variants.mp4"))
    ap.add_argument("--slow", type=float, default=1.0, help="playback slow-down factor (2 = half speed)")
    ap.add_argument("--panels", nargs="+", default=list(C.CLIPS), help=f"clips to show, from {list(C.CLIPS)}")
    ap.add_argument("--labels", nargs="+", default=None, help="panel titles (default: the clip names)")
    a = ap.parse_args()
    labels = a.labels or a.panels
    assert len(labels) == len(a.panels)

    panels = []
    for name, label in zip(a.panels, labels):
        robot, path = C.CLIPS[name]
        m = render_model(robot)
        q = np.load(path)["joint_pos"].astype(float)
        assert q.shape[1] == m.nq, (name, q.shape, m.nq)
        metrics, _, _ = C.analyse(robot, path)
        panels.append(dict(name=label, m=m, d=mujoco.MjData(m), r=mujoco.Renderer(m, H, W), q=q, k=metrics,
                           az=yaw_of(q[0, 3:7]) - 90.0))
    T = min(len(p["q"]) for p in panels)
    font = ImageFont.load_default()
    fps = 50.0 / a.slow
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W * len(panels)}x{H + HEAD}",
           "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(T):
        row = []
        seg = next(s for s in SEGMENTS if s[0] <= t < s[1])[2]
        for p in panels:
            d, q = p["d"], p["q"][t]
            d.qpos[:] = q
            mujoco.mj_forward(p["m"], d)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [q[0], q[1], 0.5]
            cam.distance = 2.3
            cam.azimuth = p["az"]
            cam.elevation = -8.0
            p["r"].update_scene(d, camera=cam)
            img = np.asarray(p["r"].render())
            head = Image.new("RGB", (W, HEAD), (255, 255, 255))
            dr = ImageDraw.Draw(head)
            k = p["k"]
            dr.text((6, 3), f"{p['name']}   f{t:3d}  ({seg})", fill=(0, 0, 0), font=font)
            dr.text((6, 19), f"trunk lean {k['lean'][t]:3.0f} deg   waist load {k['load'][t]:4.1f} Nm", fill=(0, 0, 0), font=font)
            dr.text((6, 35), f"lowest arm geom {k['hand'][t]:5.1f} cm above floor", fill=(0, 0, 0), font=font)
            frame = np.concatenate([np.asarray(head), img], 0)
            frame[:, -1] = 0  # panel separator
            row.append(frame)
        proc.stdin.write(np.concatenate(row, 1).astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    print("wrote", a.out, f"({T} frames, {fps:g} fps)")


if __name__ == "__main__":
    main()
