#!/usr/bin/env python3
"""Push-recovery video of the X2 loco FastSAC policy, replayed from measure_extended.py push data (no new simulation).

The IsaacSim rollout states (root pose + 29 joint angles per 50 Hz control step) logged by measure_extended.py
--preset push are set as MuJoCo qpos on the training MJCF (data/robots/x2/x2_ultra_29dof.xml, read only) and rendered
offscreen (EGL). Contacts are not simulated again; what you see is exactly the IsaacSim trajectory.

Layout: 2 rows (walk vx 0.5 m/s, stand) x 4 columns (push 0.5, 1.0, 1.5, 2.0 m/s), one push event per panel, all
aligned on the push. Event choice (deterministic): a counted push (env alive >= 2 s), lateral (left or right in the
base yaw frame, where most falls happen), >= 3.5 s before the next push; for 2.0 m/s a push that ended in a fall,
otherwise the recovered push whose recovery time is closest to the group median (same definitions as
analyze_extended.py, whose push_analysis is reused). Camera: follows the pelvis, looks perpendicular to the push so
the push goes left -> right on screen. A red arrow pointing at the pelvis shows the push direction (length grows with the magnitude) for 0.3 s.
Pass 1: real time, 1 s before to 3.5 s after the push. Pass 2: 0.25x slow motion of -0.2 .. +1.6 s (joint angles
interpolated linearly, root orientation by normalized lerp). After a termination the panel freezes on the last state
before the reset and is marked FELL.

usage (retargeting python with mujoco + PIL, repo root):
  MUJOCO_GL=egl /home/cai/.holosoma_deps/miniconda3/envs/hsretargeting/bin/python \
      validation/results/x2_loco/fast_sac_eval/render_push_video.py \
      [--npz validation/results/x2_loco/fast_sac_eval/extended/model_0050000_push_set.npz] [--out <mp4>]
Output: <out>.mp4 (1280x720, H.264, yuv420p, +faststart) and <out>.json (the chosen events).
"""

from __future__ import annotations

import argparse
import json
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
import analyze_extended as A  # noqa: E402

REPO = HERE.parents[3]
XML = REPO / "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
FFMPEG = "/home/cai/.holosoma_deps/miniconda3/envs/hssim/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, PH, HEAD, TITLE = 320, 290, 50, 40  # panel width, render height, panel header, global title -> 1280 x 720
MAGS = (0.5, 1.0, 1.5, 2.0)
ROWS = (("walk_vx0.5", "walk vx 0.5 m/s"), ("stand", "stand"))


def build_model():
    spec = mujoco.MjSpec.from_file(str(XML))
    tex = spec.add_texture(name="grid_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.80, 0.80, 0.78], rgb2=[0.70, 0.70, 0.68], width=512, height=512)
    mat = spec.add_material(name="grid_mat", texrepeat=[120, 120], reflectance=0.02)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.94, 0.95], rgb2=[0.62, 0.68, 0.75], width=256, height=256)
    spec.worldbody.add_geom(name="video_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[60, 60, 0.1], material="grid_mat",
                            contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 5], dir=[0.2, 0.3, -1], diffuse=[0.75, 0.75, 0.75],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, PH)
    return m


def pick_events(d, res, events):
    T = d["dones"].shape[0]
    out = []
    for fam, _ in ROWS:
        for mag in MAGS:
            g = f"{fam}_push{mag:g}"
            cand = [ev for ev in events if ev["group"] == g and ev["ok"] and ev["k"] >= 50 and ev["k"] + 175 < T
                    and (ev["kn"] - ev["k"] >= 175 or ev["fell"]) and (45 <= abs(ev["dir_deg"]) < 135)]
            want_fall = mag == 2.0
            sel = [ev for ev in cand if ev["fell"] == want_fall and (want_fall or ev["recovered"])]
            if not sel:
                sel = [ev for ev in cand if not ev["fell"] and ev["recovered"]] or cand
            if want_fall:
                sel.sort(key=lambda ev: (ev["t_fall"], ev["env"]))
                ev = sel[len(sel) // 2]
            else:
                med = res[g]["recovery_s"].get("median", 0.0)
                ev = min(sel, key=lambda ev: (abs(ev["recovery_s"] - med), ev["env"]))
            out.append(ev)
    return out


def qpos_at(d, m, adr, e, t, origin):
    """Fractional control step t -> MuJoCo qpos (root position relative to origin)."""
    t0 = int(np.floor(t))
    a = t - t0
    t1 = min(t0 + 1, d["root"].shape[0] - 1)
    r0, r1 = d["root"][t0, e], d["root"][t1, e]
    q = np.zeros(m.nq)
    q[0:3] = (1 - a) * r0[:3] + a * r1[:3] - np.array([origin[0], origin[1], 0.0])
    x0, x1 = r0[3:7], r1[3:7]
    if np.dot(x0, x1) < 0:
        x1 = -x1
    qq = (1 - a) * x0 + a * x1
    qq /= np.linalg.norm(qq)
    q[3:7] = [qq[3], qq[0], qq[1], qq[2]]  # xyzw -> wxyz
    q[adr] = (1 - a) * d["q"][t0, e] + a * d["q"][t1, e]
    return q


def add_arrow(scn, p0, p1, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, np.asarray(p0, float), np.asarray(p1, float))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=str(HERE / "extended/model_0050000_push_set.npz"))
    ap.add_argument("--out", default=str(HERE / "extended/x2_fastsac_50k_push_recovery.mp4"))
    a = ap.parse_args()
    d = A.load(a.npz)
    res, events = A.push_analysis(d)
    evs = pick_events(d, res, events)
    cdt = float(d["control_dt"])
    names = [str(n) for n in d["dof_names"]]
    m = build_model()
    adr = np.array([m.joint(n).qposadr[0] for n in names])
    rend = mujoco.Renderer(m, PH, W)
    data = mujoco.MjData(m)
    f_s, f_m, f_b, f_t = (ImageFont.truetype(FONT, 11), ImageFont.truetype(FONT, 12), ImageFont.truetype(FONT_B, 12),
                          ImageFont.truetype(FONT_B, 17))
    mode = str(d["push_mode"])
    panels = []
    for ev in evs:
        e, k = ev["env"], ev["k"]
        vec = d["push_vec"][e][list(d["push_step"][e]).index(k)]
        side = "left" if ev["dir_deg"] > 0 else "right"
        kf = k + int(round(ev["t_fall"] / cdt)) if ev["fell"] else None
        panels.append(dict(ev=ev, e=e, k=k, kf=kf, vec=vec, origin=d["root"][k, e, :2].copy(),
                           az=float(np.degrees(np.arctan2(vec[1], vec[0]))) + 90.0, side=side))
    proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{4 * W}x{TITLE + 2 * (HEAD + PH)}", "-r", "50", "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    passes = [("real time", np.arange(-50, 175 + 1, 1.0)), ("slow motion 0.25x", np.arange(-10, 80 + 1e-9, 0.25))]
    nframes = 0
    for pname, rel in passes:
        for r_ in rel:
            tiles = []
            for p in panels:
                ev, e, k, kf = p["ev"], p["e"], p["k"], p["kf"]
                t = k + r_
                fell_now = kf is not None and t >= kf - 1
                if fell_now:
                    t = kf - 1  # last state before the reset
                data.qpos[:] = qpos_at(d, m, adr, e, t, p["origin"])
                mujoco.mj_forward(m, data)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.45]
                cam.distance, cam.azimuth, cam.elevation = 2.6, p["az"], -12.0
                rend.update_scene(data, camera=cam)
                if 0 <= r_ <= 15:
                    base = data.qpos[:3].copy()
                    u = np.r_[p["vec"], 0] / max(1e-6, np.linalg.norm(p["vec"]))
                    add_arrow(rend.scene, base - u * (0.2 + 0.25 * ev["mag"]), base - u * 0.12, (0.89, 0.29, 0.28, 1.0))
                img = Image.fromarray(rend.render())
                head = Image.new("RGB", (W, HEAD), (252, 252, 251))
                dr = ImageDraw.Draw(head)
                row_label = dict(ROWS)[ev["group"].split("_push")[0]]
                dr.text((6, 3), f"{row_label} | push {ev['mag']:g} m/s {p['side']}", fill=(11, 11, 11), font=f_b)
                vel = np.linalg.norm(d["root"][int(np.floor(t)), e, 7:9])
                dr.text((6, 19), f"t {r_ * cdt:+.2f} s from push   base speed {vel:.2f} m/s", fill=(82, 81, 78), font=f_s)
                if r_ < 0:
                    status, col = "before push", (82, 81, 78)
                elif ev["fell"]:
                    status, col = (f"FELL at +{ev['t_fall']:.2f} s (contact termination)", (208, 59, 59)) if fell_now \
                        else ("falling...", (208, 59, 59))
                else:
                    rs = ev["recovery_s"]
                    status, col = (f"velocity recovered in {rs:.1f} s", (0, 99, 0)) if r_ * cdt >= rs \
                        else ("recovering", (82, 81, 78))
                dr.text((6, 33), status, fill=col, font=f_m)
                tile = np.concatenate([np.asarray(head), np.asarray(img)], 0)
                tile[:, -1] = 200
                tile[-1, :] = 200
                tiles.append(tile)
            rows = [np.concatenate(tiles[i * 4 : (i + 1) * 4], 1) for i in range(2)]
            title = Image.new("RGB", (4 * W, TITLE), (252, 252, 251))
            dt_ = ImageDraw.Draw(title)
            dt_.text((10, 9), f"X2 FastSAC 50k: push recovery ({pname})", fill=(11, 11, 11), font=f_t)
            dt_.text((4 * W - 560, 6), f"IsaacSim states (flat plane) replayed in MuJoCo; push = base xy velocity {mode} to "
                                         f"the vector,", fill=(82, 81, 78), font=f_s)
            dt_.text((4 * W - 560, 21), "random env with a lateral push; red arrow = push velocity",
                     fill=(82, 81, 78), font=f_s)
            frame = np.concatenate([np.asarray(title)] + rows, 0)
            proc.stdin.write(frame.astype(np.uint8).tobytes())
            nframes += 1
        # 0.5 s hold between passes
        for _ in range(25):
            proc.stdin.write(frame.astype(np.uint8).tobytes())
            nframes += 1
    proc.stdin.close()
    proc.wait()
    meta = dict(npz=a.npz, out=a.out, frames=nframes, fps=50, push_mode=mode, panels=[
        dict(group=p["ev"]["group"], env=int(p["e"]), push_step=int(p["k"]), push_vec=[float(x) for x in p["vec"]],
             dir_deg_yaw_frame=p["ev"]["dir_deg"], fell=p["ev"]["fell"], t_fall_s=p["ev"]["t_fall"],
             recovery_s=p["ev"]["recovery_s"], support=p["ev"]["support"]) for p in panels])
    Path(a.out).with_suffix(".json").write_text(json.dumps(A.jsonable(meta), indent=1))
    print("wrote", a.out, f"({nframes} frames, 50 fps)")
    rend.close()


if __name__ == "__main__":
    main()
