#!/usr/bin/env python3
"""Before / after comparison video of a whole-body-tracking motion reference: what did an edit change?

Both references (holosoma WBT npz: fps, joint_pos = root xyz + root quat wxyz + joints, joint_names) are replayed
through MuJoCo forward kinematics and rendered offscreen into one 1280x720 H.264 video made to be read on a phone.

Layout
  header      title, frame / time, current playback speed (and why it is slow)
  top row     whole body BEFORE | whole body AFTER | AFTER with the BEFORE pose as a violet ghost.
              One tracking camera for all three: it follows the smoothed mean pelvis position, its direction is
              fixed in the world (side view of the mean heading, --azimuth / --view-offset to change).
              The ghost is drawn only where the before pose is at least 12 mm in front of the after picture, so
              identical poses show no ghost at all.
  bottom row  feet close-ups: BEFORE left, BEFORE right | AFTER left, AFTER right. Orthographic camera looking
              exactly horizontally from the right side of the foot (toes point right), so the floor (z = 0) is one
              horizontal line: anything under the line is inside the floor (painted red), and a tilted sole shows
              as a tilted / opened sole outline (thin line: hull of the sole points; dot: the lowest sole point).
              Only the shank and foot of that leg are drawn. The camera follows the smoothed foot position; its
              direction is fixed during every stance phase and only turns while the foot is in the air. The ticks
              under the floor line are fixed in the world (5 cm). A touchdown is marked by a yellow frame, a ring
              at the first contact point and a banner (and a yellow disc on the floor in the whole-body views).
              Under each close-up: sole tilt (deg) and lowest sole point (mm), red when the sole is more than
              --dig-mm under the floor, or tilted more than --tilt-deg at a contact frame (a frame of a stance
              phase, or of a landing from its contact frame on, as found by measure_reference_feet.py; a foot
              that rolls off or slides outside a stance phase is not a contact frame and stays grey).
  timeline    red where a clip breaks one of the two rules, yellow triangles at touchdowns, yellow bands where
              the video runs in slow motion, the pose difference curve and the play head.
  end card    deepest sole point, stance shake, tilt at each touchdown, largest posture change, before | after.

Pace: real time (--speed), --slow (0.25x) around each touchdown and around the --diff-peaks frames where the two
references differ most (mean body displacement); each touchdown frame is also held for --hold seconds.

The sole points, stance phases and touchdowns come from measure_reference_feet.py (imported, same options).

usage (retargeting python, it has mujoco; needs an ffmpeg binary, default: PATH or the hssim environment's):
  python render_reference_compare.py --before A.npz --after B.npz --mjcf MODEL.xml --out OUT.mp4 --title "kick2" \
      [--label-before orig --label-after fixed] [--stills DIR]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_reference_feet as M  # noqa: E402

# ---------------------------------------------------------------- layout (pixels)
W, H = 1280, 720
HEAD_H = 42
TOP_Y, TOP_H = HEAD_H, 300
TOP_X = (0, 426, 853, W)  # whole body before | after | ghost
BODY_W = 427
CAPTION_H = 28  # caption bar at the bottom of each whole-body panel
BODY_FLOOR, BODY_TOP = 60, 12  # floor row above the panel bottom / highest point under the panel top
CU_Y, CU_H, CU_W = TOP_Y + TOP_H, 216, 320  # four feet close-ups
STRIP_Y, STRIP_H = CU_Y + CU_H, 68  # numbers under each close-up
TL_Y = STRIP_Y + STRIP_H
TL_H = H - TL_Y
TL_X0, TL_X1 = 92, W - 14
FLOOR_FRAC = 0.80  # floor line at this fraction of the close-up height

BG = (17, 20, 26)
STRIP_BG = (26, 30, 38)
WHITE = (242, 244, 247)
GREY = (150, 157, 168)
LEGEND = (196, 201, 210)
BEFORE_C = (186, 152, 255)  # violet
AFTER_C = (72, 200, 255)  # cyan
GHOST_C, GHOST_EDGE = (170, 120, 255), (88, 44, 200)  # the before pose in the ghost panel
RED = (255, 70, 70)
YELLOW = (255, 212, 40)
CU_SKY = (36, 42, 54)
GROUND = (72, 79, 92)
FLOOR_LINE = (236, 239, 243)
FEET = ("left", "right")
GROUP_FLOOR, GROUP_BODY, GROUP_HIDDEN, GROUP_FOOT = 0, 1, 3, {"left": 4, "right": 5}
GHOST_EPS = 0.012  # m: the before pose is drawn as a ghost where it is this much in front of the after picture
FFMPEG_FALLBACK = "/home/cai/.holosoma_deps/miniconda3/envs/hssim/bin/ffmpeg"


# ---------------------------------------------------------------- small helpers
_FONTS: dict = {}


def font(size: int, bold: bool = True, cjk: bool = False):
    key = (size, bold, cjk)
    if key not in _FONTS:
        names = ["NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"] if cjk else []
        names.append("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        for n in names:
            try:
                _FONTS[key] = ImageFont.truetype(n, size)
                break
            except OSError:
                continue
        else:
            _FONTS[key] = ImageFont.load_default(size)
    return _FONTS[key]


def fitted(dr, s: str, size: int, bold: bool, max_w: float | None):
    cjk = any(ord(c) > 0x2E7F for c in s)
    f = font(size, bold, cjk)
    while max_w and size > 11 and dr.textlength(s, font=f) > max_w:
        size -= 1
        f = font(size, bold, cjk)
    return f


def put(dr, xy, s, size, fill=WHITE, bold=True, anchor="la", max_w=None, stroke=0):
    f = fitted(dr, s, size, bold, max_w)
    dr.text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0))
    return dr.textlength(s, font=f)


def chip(dr, x, y, s, size, bg, fg=(8, 10, 14), pad=7, max_w=None, anchor="l"):
    f = fitted(dr, s, size, True, max_w - 2 * pad if max_w else None)
    w, h = dr.textlength(s, font=f) + 2 * pad, size + 9
    if anchor == "r":
        x -= w
    elif anchor == "m":
        x -= w / 2
    dr.rounded_rectangle((x, y, x + w, y + h), radius=6, fill=bg)
    dr.text((x + pad, y + h / 2), s, font=f, fill=fg, anchor="lm")
    return x + w


def gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 with edge padding."""
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    half = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], half, 0), x, np.repeat(x[-1:], half, 0)])
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def true_runs(mask: np.ndarray):
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(idx[::2], idx[1::2])]


def convex_hull(p: np.ndarray) -> np.ndarray:
    """Indices of the 2-D convex hull, counter-clockwise (monotone chain)."""
    order = np.lexsort((p[:, 1], p[:, 0]))

    def half(idx):
        h: list[int] = []
        for i in idx:
            while len(h) >= 2:
                a, b = p[h[-1]] - p[h[-2]], p[i] - p[h[-2]]
                if a[0] * b[1] - a[1] * b[0] > 0:
                    break
                h.pop()
            h.append(int(i))
        return h

    return np.array(half(order)[:-1] + half(order[::-1])[:-1])


def short(name: str) -> str:
    name = name.replace("_joint", "").replace("_link", "").replace("_", " ")
    return "L " + name[5:] if name.startswith("left ") else "R " + name[6:] if name.startswith("right ") else name


def mm(v: float, always: bool = False) -> str:
    """Signed millimetres, one decimal (only under 10 mm unless always); never '-0'."""
    s = f"{v:+.1f}" if always or abs(v) < 9.95 else f"{v:+.0f}"
    if float(s) == 0:
        s = s.replace("-", "+")
    return s.replace("-", "−")


# ---------------------------------------------------------------- reference clip: kinematics and foot series
class Clip:
    def __init__(self, path, model: mujoco.MjModel, a):
        self.path = Path(path)
        d = np.load(self.path, allow_pickle=True)
        names = [str(n) for n in d["joint_names"]]
        self.fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        q = np.asarray(d["joint_pos"], float)
        self.T = T = len(q)
        adr = [model.jnt_qposadr[model.joint(n).id] for n in names]
        self.qpos = np.tile(model.qpos0, (T, 1))
        self.qpos[:, :7] = q[:, :7]
        self.qpos[:, adr] = q[:, 7:]
        self.res = M.analyse(self.path, model, a)  # stance phases, touchdowns, shake ...
        data = mujoco.MjData(model)
        body = {s: model.body(f"{s}_ankle_roll_link").id for s in FEET}
        torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.xpos = np.zeros((T, model.nbody, 3))
        solid = [g for g in range(model.ngeom) if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                 and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.gpos, self.grad = np.zeros((T, len(solid), 3)), model.geom_rbound[solid]  # bounding spheres, to frame the camera
        pos = {s: np.zeros((T, 3)) for s in FEET}
        rot = {s: np.zeros((T, 3, 3)) for s in FEET}
        self.lean = np.full(T, np.nan)  # torso z axis against the vertical (deg)
        for t in range(T):
            data.qpos[:] = self.qpos[t]
            mujoco.mj_kinematics(model, data)
            self.xpos[t] = data.xpos
            self.gpos[t] = data.geom_xpos[solid]
            for s, b in body.items():
                pos[s][t] = data.xpos[b]
                rot[s][t] = data.xmat[b].reshape(3, 3)
            if torso >= 0:
                self.lean[t] = np.degrees(np.arccos(np.clip(data.xmat[torso][8], -1, 1)))
        w, x, y, z = self.qpos[:, 3:7].T
        self.yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.feet = {s: self._foot(model, body[s], pos[s], rot[s], self.res["feet"][s], a) for s in FEET}

    @staticmethod
    def _foot(model, b, pos, rot, f, a) -> dict:
        """Per-frame sole series, with the same sole points and definitions as measure_reference_feet.analyse."""
        T = len(pos)
        c, r = M.sole_points(model, b)
        world = pos[:, None, :] + np.einsum("tij,pj->tpi", rot, c)
        bottom = world[:, :, 2] - r[None, :]
        low, i, ar = bottom.min(1), bottom.argmin(1), np.arange(T)
        lowpt = np.column_stack([world[ar, i, 0], world[ar, i, 1], low])
        centre_local = np.append(c[:, :2].mean(0), (c[:, 2] - r).min())
        centre = pos + rot @ centre_local
        hull = convex_hull(c[:, :2])  # sole outline: hull of the sole points, pushed out by their radius
        v = c[hull, :2] - c[hull, :2].mean(0)
        out_xy = c[hull, :2] + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * r[hull, None]
        outline = pos[:, None, :] + np.einsum("tij,pj->tpi", rot, np.column_stack([out_xy, np.full(len(hull), centre_local[2])]))
        tilt = np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1, 1)))
        stance, landing = np.zeros(T, bool), np.zeros(T, bool)
        spans = [(p["start"], p["end"]) for p in f["phases"]]
        for lo, hi in spans:
            stance[lo : hi + 1] = True
        shown = {}  # frame -> touchdown event whose marker is on screen
        for e in f["touchdowns"]:
            k = e["frame"]
            lo = max(k, next((p["start"] for p in f["phases"] if p["end"] >= k), k))
            landing[k : lo + 1] = True  # contact frame of the landing until its stance phase starts
            spans.append((k, lo))
            for t in range(k, min(T, k + a.slow_post + 1)):
                shown[t] = e
        contact = stance | landing
        return dict(low=low, lowpt=lowpt, centre=centre, outline=outline, tilt=tilt, yaw=np.arctan2(rot[:, 1, 0], rot[:, 0, 0]),
                    stance=stance, landing=landing, contact=contact, dig=low < -a.dig_mm * 1e-3,
                    tilted=contact & (tilt > a.tilt_deg), shown=shown, spans=spans, td=f["touchdowns"], phases=f["phases"])

    def foot_stats(self, s: str) -> dict:
        F, p = self.feet[s], self.feet[s]["phases"]
        out = dict(low=float(F["low"].min() * 1e3), low_f=int(F["low"].argmin()), dig=int(F["dig"].sum()),
                   shake=float("nan"), pos_shake=float("nan"), tilt_max=float("nan"))
        if p:
            w = np.array([x["end"] - x["start"] + 1 for x in p], float)
            out.update(shake=float(np.sqrt(np.average([x["shake"] ** 2 for x in p], weights=w))),
                       pos_shake=float(np.sqrt(np.average([x["pos_shake"] ** 2 for x in p], weights=w))),
                       tilt_max=max(x["tilt_max"] for x in p))
        return out


def pose_diff(model, B: Clip, A: Clip, T: int) -> dict:
    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    adr = [model.jnt_qposadr[j] for j in hinge]
    dq = np.degrees(np.abs(A.qpos[:T, adr] - B.qpos[:T, adr]))
    dx = np.linalg.norm(A.xpos[:T, 1:] - B.xpos[:T, 1:], axis=2)
    return dict(dq=dq, jn=[short(model.joint(j).name) for j in hinge], dx=dx,
                bn=[short(model.body(i).name) for i in range(1, model.nbody)], score=dx.mean(1))


def match_touchdowns(B: Clip, A: Clip, tol: int = 12):
    """(foot, before event or None, after event or None), paired by foot and nearest contact frame."""
    rows = []
    for s in FEET:
        eb, ea, used = B.feet[s]["td"], A.feet[s]["td"], set()
        for x in eb:
            near = [j for j in range(len(ea)) if j not in used and abs(ea[j]["frame"] - x["frame"]) <= tol]
            j = min(near, key=lambda j: abs(ea[j]["frame"] - x["frame"])) if near else None
            used.add(j)
            rows.append((s, x, ea[j] if j is not None else None))
        rows += [(s, None, ea[j]) for j in range(len(ea)) if j not in used]
    return sorted(rows, key=lambda r: (r[1] or r[2])["frame"])


# ---------------------------------------------------------------- cameras (one path shared by before and after)
def body_camera(B: Clip, A: Clip, T: int, a, fovy: float, aspect: float) -> dict:
    look = gauss(0.5 * (B.qpos[:T, :2] + A.qpos[:T, :2]), a.cam_smooth)
    if a.azimuth is None:  # side view of the mean heading, from the robot's right, so it faces image-right
        az = np.degrees(np.angle(np.exp(1j * B.yaw[:T]).sum() + np.exp(1j * A.yaw[:T]).sum())) + 90.0 + a.view_offset
    else:
        az = a.azimuth
    right = np.array([np.sin(np.radians(az)), -np.cos(np.radians(az))])
    pts, rad = np.concatenate([B.gpos[:T], A.gpos[:T]], 1), np.concatenate([B.grad, A.grad])
    top = (pts[..., 2] + rad).max()
    half_h = (np.abs((pts[..., :2] - look[:, None, :]) @ right) + rad).max()
    # distance and height that put the floor (at the look-at depth) BODY_FLOOR px above the panel bottom and the highest
    # point BODY_TOP px under its top; further away if the motion is wider than that
    k, c, s = np.tan(np.radians(fovy) / 2), np.cos(np.radians(a.elevation)), -np.sin(np.radians(a.elevation))
    lo, hi = 1 - 2 * BODY_FLOOR / TOP_H, 1 - 2 * BODY_TOP / TOP_H
    dist = top / (k * (lo / (c - lo * k * s) + hi / (c + hi * k * s)))
    dist = float(np.clip(max(dist, 1.12 * half_h / (k * aspect)), 1.2, 8.0))
    return dict(look=look, az=float(az), z=lo * k * dist / (c - lo * k * s), dist=dist)


def foot_camera(B: Clip, A: Clip, s: str, T: int, a, fallback_az: float) -> dict:
    """Follows the smoothed sole centre. The view direction (from the right side of the foot) is constant during each
    stance phase / landing of either clip and turns only in between, so a foot that pivots on the floor is seen pivoting."""
    FB, FA = B.feet[s], A.feet[s]
    look = gauss(0.5 * (FB["centre"][:T, :2] + FA["centre"][:T, :2]), a.foot_smooth)
    heading = np.exp(1j * FB["yaw"][:T]) + np.exp(1j * FA["yaw"][:T])
    spans = []
    for lo, hi in sorted(x for x in FB["spans"] + FA["spans"] if x[0] < T):
        if spans and lo <= spans[-1][1] + 3:
            spans[-1][1] = max(spans[-1][1], min(hi, T - 1))
        else:
            spans.append([lo, min(hi, T - 1)])
    if not spans:
        return dict(look=look, az=np.full(T, fallback_az))
    az = np.zeros(T)
    cur = float(np.angle(heading[spans[0][0] : spans[0][1] + 1].sum()))
    az[: spans[0][0]] = cur
    for i, (lo, hi) in enumerate(spans):
        az[lo : hi + 1] = cur
        if i + 1 == len(spans):
            az[hi + 1 :] = cur
            break
        nlo, nhi = spans[i + 1]
        step = float(np.angle(np.exp(1j * (np.angle(heading[nlo : nhi + 1].sum()) - cur))))
        end = max(hi + 2, nlo - 6)  # settled a few frames before the foot lands
        u = np.clip((np.arange(hi + 1, nlo) - hi) / (end - hi), 0, 1)
        az[hi + 1 : nlo] = cur + step * u * u * (3 - 2 * u)
        cur += step
    return dict(look=look, az=np.degrees(az) + 90.0)


# ---------------------------------------------------------------- MuJoCo render models
def render_model(mjcf: str, *, floor: bool, sky, size, ortho_extent: float | None = None) -> mujoco.MjModel:
    """The MJCF with a flat / gradient sky, an optional checker floor and geom groups: 0 floor, 1 body, 4 / 5 the left /
    right shank and foot, 3 everything hidden (the model's own floor, collision geoms, markers)."""
    spec = mujoco.MjSpec.from_file(str(mjcf))
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(t)
    grad = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT if len(sky) == 2 else mujoco.mjtBuiltin.mjBUILTIN_FLAT
    spec.add_texture(name="cmp_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=grad, rgb1=list(sky[0]), rgb2=list(sky[-1]),
                     width=64, height=384)
    if floor:
        tex = spec.add_texture(name="cmp_grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                               rgb1=[0.40, 0.43, 0.48], rgb2=[0.33, 0.36, 0.41], width=512, height=512)
        mat = spec.add_material(name="cmp_grid", texrepeat=[40, 40], reflectance=0.0)  # 0.5 m squares
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        spec.worldbody.add_geom(name="cmp_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], material="cmp_grid",
                                contype=0, conaffinity=0)
    spec.worldbody.add_light(name="cmp_light", pos=[0, 0, 4], dir=[0.2, 0.1, -1], diffuse=[0.55, 0.55, 0.55],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.5
    m.vis.headlight.specular[:] = 0.1
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, size[0])
    m.vis.global_.offheight = max(m.vis.global_.offheight, size[1])
    if ortho_extent is not None:
        m.vis.global_.orthographic = 1
        m.vis.global_.fovy = ortho_extent  # vertical extent in metres
    orig = m.geom_group.copy()
    for g in range(m.ngeom):
        if m.geom(g).name == "cmp_floor":
            m.geom_group[g] = GROUP_FLOOR
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.geom_contype[g] or m.geom_conaffinity[g] or orig[g] > 2:
            m.geom_group[g] = GROUP_HIDDEN
        else:
            m.geom_group[g] = GROUP_BODY
    for s in FEET:  # foot, ankle and shank: the last three bodies of the leg
        b = m.body(f"{s}_ankle_roll_link").id
        chain = {b, m.body_parentid[b], m.body_parentid[m.body_parentid[b]]}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in chain and m.geom_group[g] == GROUP_BODY:
                m.geom_group[g] = GROUP_FOOT[s]
    return m


def scene_option(groups) -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [int(i in groups) for i in range(6)]
    opt.sitegroup[:] = 0
    return opt


def add_disc(scene, xy, radius, rgba) -> None:
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, 0.002, 0.0]),
                            np.array([xy[0], xy[1], 0.004]), np.eye(3).ravel(), np.array(rgba, np.float32))
        scene.ngeom += 1


# ---------------------------------------------------------------- the video
class Compare:
    def __init__(self, a):
        self.a = a
        plain = mujoco.MjModel.from_xml_path(a.mjcf)
        self.B, self.A = Clip(a.before, plain, a), Clip(a.after, plain, a)
        self.clips = (("before", self.B, BEFORE_C, a.label_before), ("after", self.A, AFTER_C, a.label_after))
        if self.B.fps != self.A.fps:
            raise SystemExit(f"fps differ: before {self.B.fps:g}, after {self.A.fps:g}")
        self.fps = self.B.fps
        self.T = T = min(self.B.T, self.A.T)
        if self.B.T != self.A.T:
            print(f"warning: {self.B.T} vs {self.A.T} frames, comparing the first {T} by index")
        self.diff = pose_diff(plain, self.B, self.A, T)
        self.td_rows = match_touchdowns(self.B, self.A)

        # whole body: perspective, checker floor, gradient sky
        self.mb = render_model(a.mjcf, floor=True, sky=((0.62, 0.67, 0.74), (0.34, 0.38, 0.45)), size=(BODY_W, TOP_H))
        self.mb.vis.global_.fovy = 40.0
        self.rb = mujoco.Renderer(self.mb, TOP_H, BODY_W)
        self.db = {k: mujoco.MjData(self.mb) for k in ("before", "after")}
        self.opt_body = scene_option({GROUP_FLOOR, GROUP_BODY, *GROUP_FOOT.values()})
        self.light = mujoco.mj_name2id(self.mb, mujoco.mjtObj.mjOBJ_LIGHT, "cmp_light")
        self.cam_body = body_camera(self.B, self.A, T, a, 40.0, BODY_W / TOP_H)

        # feet: orthographic, no floor geom (the floor is drawn as the exact z = 0 line), flat sky
        self.scale = CU_W / a.foot_view  # pixels per metre
        self.cu_z = (0.5 - (1 - FLOOR_FRAC)) * CU_H / self.scale  # camera height that puts z = 0 on the floor row
        self.floor_row = int(round(CU_H / 2 + self.scale * self.cu_z))
        self.mf = render_model(a.mjcf, floor=False, sky=(np.array(CU_SKY) / 255.0,), size=(CU_W, CU_H), ortho_extent=CU_H / self.scale)
        self.rf = mujoco.Renderer(self.mf, CU_H, CU_W)
        self.df = {k: mujoco.MjData(self.mf) for k in ("before", "after")}
        self.opt_foot = {s: scene_option({GROUP_FOOT[s]}) for s in FEET}
        self.cam_foot = {s: foot_camera(self.B, self.A, s, T, a, self.cam_body["az"]) for s in FEET}
        self.rf.update_scene(self.df["before"], mujoco.MjvCamera(), scene_option(set()))
        self.cu_bg = self.rf.render()[0, 0].astype(np.int16)  # the sky colour as rendered

        self._plan()
        self.timeline = self._timeline()

    def close(self):
        self.rb.close()
        self.rf.close()

    # ------------------------------------------------------------ pace
    def _plan(self):
        a, T = self.a, self.T
        self.td_frames = sorted({e["frame"] for _, c, _, _ in self.clips for s in FEET for e in c.feet[s]["td"] if e["frame"] < T})
        score, self.diff_frames = self.diff["score"].copy(), []
        for _ in range(a.diff_peaks):
            k = int(score.argmax())
            if score[k] < a.diff_min:
                break
            self.diff_frames.append(k)
            score[max(0, k - int(self.fps)) : k + int(self.fps) + 1] = -1
        self.why = np.full(T, "", dtype=object)
        for k in self.diff_frames:
            self.why[max(0, k - a.slow_pre) : k + a.slow_pre + 1] = "largest change"
        for k in self.td_frames:
            self.why[max(0, k - a.slow_pre) : k + a.slow_post + 1] = "touchdown"
        self.slow = self.why != ""
        rep = lambda v: max(1, int(round(1.0 / v)))
        base, slow = f"{a.speed:g}×" + (" real time" if a.speed == 1 else ""), f"{min(a.slow, a.speed):g}× slow"
        self.plan = [(0, int(round(a.lead_in * self.fps)), "start", "")] if a.lead_in > 0 else []
        for t in range(T):
            self.plan.append((t, rep(min(a.slow, a.speed)), slow, self.why[t]) if self.slow[t] else (t, rep(a.speed), base, ""))
            if t in self.td_frames and a.hold > 0:
                self.plan.append((t, int(round(a.hold * self.fps)), "paused", "touchdown"))

    # ------------------------------------------------------------ timeline strip (static part)
    def fx(self, t: float) -> float:
        return TL_X0 + (TL_X1 - TL_X0) * t / max(self.T - 1, 1)

    def _timeline(self) -> Image.Image:
        T, a = self.T, self.a
        im = Image.new("RGB", (W, TL_H), BG)
        dr = ImageDraw.Draw(im, "RGBA")
        for lo, hi in true_runs(self.slow):
            dr.rectangle((self.fx(lo - 0.5), 0, self.fx(hi + 0.5), 74), fill=(*YELLOW, 70))
            for y in (0, 71):
                dr.rectangle((self.fx(lo - 0.5), y, self.fx(hi + 0.5), y + 3), fill=YELLOW)
        for (name, clip, col, _), y in zip(self.clips, (8, 30)):
            put(dr, (10, y + 9), name, 17, col, anchor="lm")
            dr.rectangle((TL_X0, y, TL_X1, y + 18), fill=tuple(int(c * 0.30) for c in col))
            bad = np.zeros(T, bool)
            for s in FEET:
                bad |= clip.feet[s]["dig"][:T] | clip.feet[s]["tilted"][:T]
            for lo, hi in true_runs(bad):
                dr.rectangle((self.fx(lo - 0.5), y, max(self.fx(hi + 0.5), self.fx(lo - 0.5) + 2), y + 18), fill=RED)
            for s in FEET:
                for e in clip.feet[s]["td"]:
                    x = self.fx(e["frame"])
                    dr.polygon([(x - 8, y - 4), (x + 8, y - 4), (x, y + 12)], fill=YELLOW, outline=(0, 0, 0))
        y, sc = 52, self.diff["score"]
        put(dr, (10, y + 9), "Δ pose", 17, WHITE, anchor="lm")
        dr.rectangle((TL_X0, y, TL_X1, y + 18), fill=(38, 43, 53))
        if sc.max() > 1e-4:
            pts = [(self.fx(t), y + 18 - 17 * sc[t] / sc.max()) for t in range(T)]
            dr.polygon([(TL_X0, y + 18), *pts, (TL_X1, y + 18)], fill=(225, 228, 233))
            put(dr, (TL_X1 - 4, y + 9), f"max {sc.max() * 100:.1f} cm", 14, WHITE, anchor="rm", stroke=2)
        else:
            put(dr, (TL_X0 + 8, y + 9), "identical", 14, GREY, anchor="lm")
        x, y = 10, 83
        dr.rectangle((x, y - 6, x + 12, y + 6), fill=RED)
        x += 18 + put(dr, (x + 18, y), f"sole > {a.dig_mm:g} mm under the floor, or tilted > {a.tilt_deg:g}° in stance / at landing",
                      18, LEGEND, bold=False, anchor="lm") + 22
        dr.polygon([(x, y - 6), (x + 14, y - 6), (x + 7, y + 7)], fill=YELLOW)
        x += 20 + put(dr, (x + 20, y), "touchdown", 18, LEGEND, bold=False, anchor="lm") + 22
        dr.rectangle((x, y - 6, x + 14, y + 6), fill=(*YELLOW, 110))
        x += 20 + put(dr, (x + 20, y), "slow motion", 18, LEGEND, bold=False, anchor="lm") + 22
        dr.rectangle((x, y - 6, x + 14, y + 6), fill=BEFORE_C)
        put(dr, (x + 20, y), "ghost = before pose", 18, LEGEND, bold=False, anchor="lm", max_w=W - x - 28)
        return im

    # ------------------------------------------------------------ whole body panels
    def _body(self, key: str, clip: Clip, t: int):
        m, d, cam_path = self.mb, self.db[key], self.cam_body
        d.qpos[:] = clip.qpos[t]
        m.light_pos[self.light, :2] = cam_path["look"][t]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [*cam_path["look"][t], cam_path["z"]]
        cam.distance, cam.azimuth, cam.elevation = cam_path["dist"], cam_path["az"], self.a.elevation
        self.rb.update_scene(d, cam, self.opt_body)
        self.rb.enable_depth_rendering()
        depth = self.rb.render().copy()
        self.rb.disable_depth_rendering()
        for s in FEET:  # touchdown marker: yellow disc on the floor under the landing foot
            e = clip.feet[s]["shown"].get(t)
            if e is not None:
                add_disc(self.rb.scene, clip.feet[s]["centre"][e["frame"], :2], 0.17, (1.0, 0.83, 0.16, 0.85))
        return self.rb.render().copy(), depth

    def _ghost(self, rgb_b, dep_b, rgb_a, dep_a) -> np.ndarray:
        mask = dep_b < dep_a - GHOST_EPS
        inner = mask.copy()
        inner[1:] &= mask[:-1]
        inner[:-1] &= mask[1:]
        inner[:, 1:] &= mask[:, :-1]
        inner[:, :-1] &= mask[:, 1:]
        shade = 0.30 + 0.70 * rgb_b.mean(-1, keepdims=True) / 255.0  # keep the shading of the before picture
        ghost = np.array(GHOST_C, float) * shade
        out = rgb_a.astype(float)
        out[inner] = 0.25 * out[inner] + 0.75 * ghost[inner]
        out[mask & ~inner] = GHOST_EDGE
        return out.astype(np.uint8)

    # ------------------------------------------------------------ feet close-ups
    def _foot(self, key: str, clip: Clip, col, s: str, t: int) -> Image.Image:
        F, path, sc = clip.feet[s], self.cam_foot[s], self.scale
        az, look = float(path["az"][t]), path["look"][t]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.orthographic = 1
        cam.lookat[:] = [*look, self.cu_z]
        cam.distance, cam.azimuth, cam.elevation = 2.0, az, 0.0
        self.rf.update_scene(self.df[key], cam, self.opt_foot[s])
        img = self.rf.render().copy()
        robot = np.abs(img.astype(np.int16) - self.cu_bg).sum(-1) > 30
        fr = self.floor_row
        below = np.zeros_like(robot)
        below[fr:] = True
        img[below & ~robot] = GROUND
        sunk = below & robot  # the part of the foot that is inside the floor
        img[sunk] = (0.2 * img[sunk] + 0.8 * np.array(RED)).astype(np.uint8)
        img[fr : fr + 2][~robot[fr : fr + 2]] = FLOOR_LINE
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")
        right = np.array([np.sin(np.radians(az)), -np.cos(np.radians(az))])
        px = lambda p: (CU_W / 2 + sc * float((p[:2] - look) @ right), CU_H / 2 - sc * (float(p[2]) - self.cu_z))
        off = float(look @ right)  # world-fixed floor ticks every 5 cm
        for n in range(int(np.ceil((off - CU_W / 2 / sc) / 0.05)), int(np.floor((off + CU_W / 2 / sc) / 0.05)) + 1):
            u = CU_W / 2 + sc * (n * 0.05 - off)
            dr.line((u, fr + 2, u, fr + (16 if n % 2 == 0 else 9)), fill=(170, 177, 188), width=1)
        bad_low, bad_tilt = bool(F["dig"][t]), bool(F["tilted"][t])
        line = RED if (bad_low or bad_tilt) else (255, 255, 255, 235) if F["contact"][t] else (215, 220, 228, 120)
        pts = [px(p) for p in F["outline"][t]]
        dr.line(pts + pts[:1], fill=line, width=2, joint="curve")
        if F["low"][t] < 0.03:  # lowest sole point
            u, v = px(F["lowpt"][t])
            dr.ellipse((u - 4, v - 4, u + 4, v + 4), fill=RED if bad_low else WHITE, outline=(0, 0, 0))
        if F["low"][t] * sc > fr - 26:  # the sole is above the picture
            put(dr, (CU_W / 2, 64), f"▲ foot {F['low'][t] * 100:.0f} cm up", 17, GREY, anchor="mm", stroke=2)
        e = F["shown"].get(t)
        if e is not None:  # touchdown marker: ring at the first contact point, banner, yellow frame
            u, v = px(F["lowpt"][e["frame"]])
            dr.ellipse((u - 15, v - 15, u + 15, v + 15), outline=YELLOW, width=3)
            dr.rectangle((1, 1, CU_W - 2, CU_H - 2), outline=YELLOW, width=3)
            chip(dr, CU_W / 2, CU_H - 28, f"TOUCHDOWN: {e['edge']}", 17, YELLOW if e["tilt"] <= self.a.tilt_deg else RED,
                 anchor="m", max_w=CU_W - 12)
        chip(dr, 8, 8, f"{key.upper()} {s[0].upper()}", 17, col)
        return im

    def _strip(self, dr, x: int, clip: Clip, s: str, t: int) -> None:
        F, a = clip.feet[s], self.a
        bad_low, bad_tilt = bool(F["dig"][t]), bool(F["tilted"][t])
        idle = WHITE if F["contact"][t] else GREY
        y = STRIP_Y
        put(dr, (x + 10, y + 6), f"tilt {F['tilt'][t]:.1f}°", 25, RED if bad_tilt else idle, max_w=140)
        put(dr, (x + CU_W - 10, y + 6), f"low {mm(F['low'][t] * 1e3)} mm", 25, RED if bad_low else idle, anchor="ra", max_w=160)
        e = F["shown"].get(t)
        if bad_low and bad_tilt:
            state, c = "in the floor, tilted", RED
        elif bad_low:
            state, c = "sole in the floor", RED
        elif bad_tilt:
            state, c = ("tilted landing" if F["landing"][t] else "tilted in stance"), RED
        elif e is not None:
            state, c = "landing", YELLOW
        elif F["stance"][t]:
            state, c = "stance: on the floor", GREY
        elif F["low"][t] < a.contact:
            state, c = "on the floor, moving", GREY
        else:
            state, c = "in the air", GREY
        if e is not None and t <= e["frame"] + 1:
            state += f"  ↓{-e['vz_last']:.2f} m/s"
        put(dr, (x + 10, y + 39), state, 20, c, bold=False, max_w=CU_W - 20)

    # ------------------------------------------------------------ one source frame (everything but the header)
    def frame(self, t: int) -> Image.Image:
        a = self.a
        im = Image.new("RGB", (W, H), BG)
        body = {key: self._body(key, clip, t) for key, clip, _, _ in self.clips}
        ghost = self._ghost(*body["before"], *body["after"])
        im.paste(Image.fromarray(body["before"][0][:, : TOP_X[1]]), (TOP_X[0], TOP_Y))
        im.paste(Image.fromarray(body["after"][0]), (TOP_X[1], TOP_Y))
        im.paste(Image.fromarray(ghost), (TOP_X[2], TOP_Y))
        for key, clip, _, _ in self.clips:
            self.df[key].qpos[:] = clip.qpos[t]
            mujoco.mj_forward(self.mf, self.df[key])
        i = 0
        for key, clip, col, _ in self.clips:
            for s in FEET:
                im.paste(self._foot(key, clip, col, s, t), (i * CU_W, CU_Y))
                i += 1
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle((0, STRIP_Y, W, STRIP_Y + STRIP_H), fill=STRIP_BG)
        dr.rectangle((0, CU_Y - CAPTION_H, W, CU_Y), fill=(12, 14, 18, 205))
        cap_y = CU_Y - CAPTION_H / 2
        i = 0
        for key, clip, col, label in self.clips:
            x = TOP_X[i]
            chip(dr, x + 8, TOP_Y + 8, key.upper() + (f"  {label}" if label else ""), 19, col, max_w=250)
            txt = f"pelvis {clip.qpos[t, 2] * 100:.0f} cm"
            if not np.isnan(clip.lean[t]):
                txt = f"trunk lean {clip.lean[t]:.0f}°   " + txt
            put(dr, (x + 10, cap_y), txt, 19, WHITE, anchor="lm", max_w=BODY_W - 20)
            td = [s for s in FEET if t in clip.feet[s]["shown"]]
            if td:
                chip(dr, TOP_X[i + 1] - 8, TOP_Y + 8, "TOUCHDOWN " + "+".join(s[0].upper() for s in td), 17, YELLOW, anchor="r")
            for s in FEET:
                self._strip(dr, (2 * i + FEET.index(s)) * CU_W, clip, s, t)
            i += 1
        x = TOP_X[2]
        end = chip(dr, x + 8, TOP_Y + 8, "AFTER", 19, AFTER_C)
        chip(dr, end + 6, TOP_Y + 8, "+ before ghost", 19, BEFORE_C)
        dq, dx = self.diff["dq"][t], self.diff["dx"][t]
        if dx.max() < 5e-4 and dq.max() < 0.05:
            put(dr, (x + 10, cap_y), "identical pose: no ghost", 19, WHITE, anchor="lm")
        else:
            j, b = int(dq.argmax()), int(dx.argmax())  # largest joint angle change, largest displacement of a body
            put(dr, (x + 10, cap_y), f"Δ max: {dq[j]:.0f}° {self.diff['jn'][j]}, {dx[b] * 100:.0f} cm", 19, WHITE, anchor="lm",
                max_w=BODY_W - 20)
        for x in TOP_X[1:3]:
            dr.line((x, TOP_Y, x, CU_Y), fill=BG, width=2)
        for i in (1, 3):
            dr.line((i * CU_W, CU_Y, i * CU_W, TL_Y), fill=BG, width=2)
        dr.line((2 * CU_W, CU_Y, 2 * CU_W, TL_Y), fill=WHITE, width=3)
        dr.line((0, CU_Y, W, CU_Y), fill=BG, width=2)
        im.paste(self.timeline, (0, TL_Y))
        x = self.fx(t)
        dr.line((x, TL_Y + 2, x, TL_Y + 72), fill=WHITE, width=3)
        dr.polygon([(x - 6, TL_Y), (x + 6, TL_Y), (x, TL_Y + 8)], fill=WHITE)
        return im

    def with_header(self, base: Image.Image, t: int, speed: str, why: str) -> bytes:
        im = base.copy()
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, W, HEAD_H - 1), fill=STRIP_BG)
        put(dr, (12, HEAD_H / 2), self.a.title, 25, WHITE, anchor="lm", max_w=450)
        put(dr, (664, HEAD_H / 2), f"frame {t} / {self.T - 1}    {t / self.fps:5.2f} s", 23, WHITE, anchor="mm")
        text = "start" if speed == "start" else f"paused: {why}" if speed == "paused" else f"speed {speed}" + (f": {why}" if why else "")
        chip(dr, W - 10, 5, text, 22, YELLOW if why else (200, 205, 213), anchor="r", max_w=400)
        return np.asarray(im).tobytes()

    # ------------------------------------------------------------ end card
    def summary_rows(self):
        a, B, A = self.a, self.B, self.A
        sb, sa = ({s: c.foot_stats(s) for s in FEET} for c in (B, A))
        lr = lambda st, fmt: "   ".join(f"{s[0].upper()} {fmt(st[s])}" for s in FEET)
        rows = []
        add = lambda label, fmt, bad=lambda x: False: rows.append(
            (label, lr(sb, fmt), lr(sa, fmt), any(bad(sb[s]) for s in FEET), any(bad(sa[s]) for s in FEET)))
        add("deepest sole point", lambda x: f"{mm(x['low'], True)} mm", lambda x: x["low"] < -a.dig_mm)
        add(f"frames > {a.dig_mm:g} mm under floor", lambda x: f"{x['dig']}", lambda x: x["dig"] > 0)
        add("stance shake: sole tilt", lambda x: f"{x['shake']:.2f}°")
        add("stance shake: sole position", lambda x: f"{x['pos_shake']:.2f} mm")
        add("largest tilt in stance", lambda x: f"{x['tilt_max']:.1f}°", lambda x: x["tilt_max"] > a.tilt_deg)
        td = sorted(self.td_rows, key=lambda r: -max(e["tilt"] for e in r[1:] if e))[: a.max_td_rows]
        cell = lambda e: f"f{e['frame']}  {e['tilt']:.1f}° {e['edge']}  ↓{-e['vz_last']:.2f} m/s" if e else "—"
        for s, eb, ea in sorted(td, key=lambda r: (r[1] or r[2])["frame"]):
            rows.append((f"touchdown, {s} foot", cell(eb), cell(ea), bool(eb and eb["tilt"] > a.tilt_deg), bool(ea and ea["tilt"] > a.tilt_deg)))
        if len(self.td_rows) > len(td):
            rows.append((f"(+{len(self.td_rows) - len(td)} flatter touchdowns)", "", "", False, False))
        if not np.isnan(B.lean).all():
            rows.append(("largest trunk lean", f"{np.nanmax(B.lean[:self.T]):.0f}°", f"{np.nanmax(A.lean[:self.T]):.0f}°", False, False))
        rows.append(("root acceleration, max", f"{B.res['root_acc_max']:.1f} m/s²", f"{A.res['root_acc_max']:.1f} m/s²", False, False))
        dq, dx = self.diff["dq"], self.diff["dx"]
        if dx.max() < 5e-4 and dq.max() < 0.05:
            notes = [("largest posture change", "none: the two references are identical")]
        else:
            (tj, j), (tb, b) = np.unravel_index(dq.argmax(), dq.shape), np.unravel_index(dx.argmax(), dx.shape)
            root = np.linalg.norm(A.qpos[: self.T, :3] - B.qpos[: self.T, :3], axis=1)
            notes = [("largest joint change", f"{self.diff['jn'][j]} {dq[tj, j]:.1f}° at f{tj}"),
                     ("largest displacement", f"{self.diff['bn'][b]} {dx[tb, b] * 100:.1f} cm at f{tb}   ·   pelvis {root.max() * 100:.1f} cm at f{root.argmax()}")]
        return rows, notes

    def end_card(self) -> bytes:
        a = self.a
        rows, notes = self.summary_rows()
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)
        put(dr, (28, 14), f"{a.title}: what changed", 30, WHITE, max_w=W - 56)
        x_b, x_a, col_w = 348, 806, 446
        chip(dr, x_b, 62, "BEFORE" + (f"  {a.label_before}" if a.label_before else ""), 21, BEFORE_C, max_w=col_w)
        chip(dr, x_a, 62, "AFTER" + (f"  {a.label_after}" if a.label_after else ""), 21, AFTER_C, max_w=col_w)
        y, bottom = 104, H - 44
        rh = min(54, (bottom - y) // (len(rows) + len(notes)))
        size = max(15, min(26, rh - 20))
        for label, tb, ta, bad_b, bad_a in rows:
            dr.line((28, y, W - 28, y), fill=(52, 58, 70))
            put(dr, (28, y + rh / 2), label, size - 2, GREY, bold=False, anchor="lm", max_w=x_b - 44)
            put(dr, (x_b, y + rh / 2), tb, size, RED if bad_b else WHITE, anchor="lm", max_w=col_w)
            put(dr, (x_a, y + rh / 2), ta, size, RED if bad_a else WHITE, anchor="lm", max_w=col_w)
            y += rh
        for label, text in notes:  # before against after: one value across both columns
            dr.line((28, y, W - 28, y), fill=(52, 58, 70))
            put(dr, (28, y + rh / 2), label, size - 2, GREY, bold=False, anchor="lm", max_w=x_b - 44)
            put(dr, (x_b, y + rh / 2), text, size, WHITE, anchor="lm", max_w=W - 28 - x_b)
            y += rh
        put(dr, (28, H - 22), f"red: sole more than {a.dig_mm:g} mm under the floor, or tilted more than {a.tilt_deg:g}° in a stance phase / at a "
            f"landing.  shake: RMS of the fast part.  ↓: descent speed at contact.", 16, GREY, bold=False, anchor="lm", max_w=W - 56)
        return np.asarray(im).tobytes()

    # ------------------------------------------------------------ encode
    def write(self) -> None:
        a = self.a
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = a.ffmpeg or shutil.which("ffmpeg") or FFMPEG_FALLBACK
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{self.fps:g}",
               "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        stills = set(self.td_frames + self.diff_frames) if a.stills else set()
        if a.stills:
            Path(a.stills).mkdir(parents=True, exist_ok=True)
        n, cached = 0, (-1, None)
        for t, reps, speed, why in self.plan:
            if cached[0] != t:
                cached = (t, self.frame(t))
            buf = self.with_header(cached[1], t, speed, why)
            if t in stills and speed != "paused":
                Image.frombytes("RGB", (W, H), buf).save(Path(a.stills) / f"{out.stem}_f{t:04d}.png")
            for _ in range(reps):
                proc.stdin.write(buf)
            n += reps
        card = self.end_card()
        if a.stills:
            Image.frombytes("RGB", (W, H), card).save(Path(a.stills) / f"{out.stem}_end.png")
        for _ in range(int(round(a.end_card * self.fps))):
            proc.stdin.write(card)
            n += 1
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
        rows, notes = self.summary_rows()
        print(f"wrote {out}: {n} frames, {n / self.fps:.1f} s at {self.fps:g} fps, {out.stat().st_size / 1e6:.2f} MB")
        print(f"  source frames {self.T}, touchdown frames {self.td_frames}, largest-change frames {self.diff_frames}, "
              f"slow-motion source frames {int(self.slow.sum())}")
        print(f"  whole-body camera: azimuth {self.cam_body['az']:.0f} deg, distance {self.cam_body['dist']:.2f} m")
        for label, tb, ta, _, _ in rows:
            print(f"  {label:32s} | {tb:44s} | {ta}")
        for label, text in notes:
            print(f"  {label:32s} | {text}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--before", required=True, help="reference npz before the edit")
    ap.add_argument("--after", required=True, help="reference npz after the edit")
    ap.add_argument("--mjcf", required=True, help="robot MJCF (floor at z = 0)")
    ap.add_argument("--out", required=True, help="output mp4")
    ap.add_argument("--title", default="reference")
    ap.add_argument("--label-before", default="", help="short name shown next to BEFORE")
    ap.add_argument("--label-after", default="", help="short name shown next to AFTER")
    g = ap.add_argument_group("pace")
    g.add_argument("--speed", type=float, default=1.0, help="base playback speed (1 = real time, 0.5 = half speed; not above 1)")
    g.add_argument("--slow", type=float, default=0.25, help="speed around touchdowns and the largest differences")
    g.add_argument("--slow-pre", type=int, default=8, help="slow-motion frames before a touchdown (and each side of a difference peak)")
    g.add_argument("--slow-post", type=int, default=10, help="slow-motion frames after a touchdown; the marker stays this long")
    g.add_argument("--hold", type=float, default=0.5, help="seconds to hold each touchdown frame (0 = off)")
    g.add_argument("--diff-peaks", type=int, default=2, help="how many largest-difference moments get slow motion")
    g.add_argument("--diff-min", type=float, default=0.01, help="mean body displacement a difference peak needs (m)")
    g.add_argument("--lead-in", type=float, default=0.8, help="seconds to hold the first frame")
    g.add_argument("--end-card", type=float, default=5.0, help="seconds of the end card")
    g = ap.add_argument_group("rules shown in red")
    g.add_argument("--dig-mm", type=float, default=2.0, help="sole lower than this under the floor (mm)")
    g.add_argument("--tilt-deg", type=float, default=5.0, help="sole tilt above this at a contact frame (deg)")
    g = ap.add_argument_group("cameras")
    g.add_argument("--azimuth", type=float, default=None, help="whole-body view direction in the world (deg); default: side view of the mean heading")
    g.add_argument("--view-offset", type=float, default=20.0, help="turn the default side view towards the front (deg)")
    g.add_argument("--elevation", type=float, default=-8.0)
    g.add_argument("--cam-smooth", type=float, default=12.0, help="smoothing of the whole-body camera path (frames, sigma)")
    g.add_argument("--foot-smooth", type=float, default=5.0, help="smoothing of the close-up camera path (frames, sigma)")
    g.add_argument("--foot-view", type=float, default=0.36, help="width of a feet close-up (m)")
    g = ap.add_argument_group("encoding")
    g.add_argument("--crf", type=int, default=20)
    g.add_argument("--ffmpeg", default=None)
    g.add_argument("--stills", default=None, help="also write PNGs of the touchdown / largest-change frames and the end card here")
    g.add_argument("--max-td-rows", type=int, default=5, help="touchdowns listed on the end card (largest tilt first)")
    g = ap.add_argument_group("stance / touchdown detection (measure_reference_feet.py)")
    g.add_argument("--contact", type=float, default=0.015)
    g.add_argument("--touch", type=float, default=0.005)
    g.add_argument("--v-slow", type=float, default=0.25)
    g.add_argument("--gap", type=int, default=2)
    g.add_argument("--min-run", type=int, default=6)
    g.add_argument("--swing-min", type=float, default=0.03)
    g.add_argument("--flat", type=float, default=3.0)
    a = ap.parse_args()
    cmp = Compare(a)
    try:
        cmp.write()
    finally:
        cmp.close()


if __name__ == "__main__":
    main()
