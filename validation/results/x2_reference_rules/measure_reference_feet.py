#!/usr/bin/env python3
"""Foot quality of a whole-body-tracking reference: does the sole shake while it stands, and how does it land?

The reference npz (holosoma WBT format: joint_pos = root xyz + root quat wxyz + joints, joint_names, fps) is replayed
through MuJoCo forward kinematics. The sole is the set of lowest points of the collision geoms of each
ankle_roll_link (capsule / sphere end points minus their radius, box corners). The floor is z = 0.

Stance phase (per foot): lowest sole point below --contact and the sole centre slower than --v-slow, gaps of up to
--gap frames merged, runs shorter than --min-run frames dropped.

Per stance phase:
  tilt        angle between the sole normal and the vertical (deg)
  wobble      range of the sole pitch and roll inside the phase (deg)
  shake       RMS of pitch / roll after removing their slow part (Savitzky-Golay, 11 frames) (deg): frame-to-frame jitter
  low         lowest sole point (mm): below 0 is in the floor, above 0 is floating
  pos shake   RMS of the sole-centre position after removing its slow part (mm)
  slide       largest distance of the sole centre from its median position in the phase (mm);  yaw: range of the
              foot heading (deg)
Per touchdown (a stance phase that follows a swing with the sole at least --swing-min up; contact frame = first frame
with the lowest sole point under --touch):
  toe_up, roll  sole pitch / roll at the contact frame (deg); tilt = angle to the floor; edge = which part is lowest
  spread        height of the highest sole point above the lowest one at the contact frame (mm)
  vz            vertical speed of the lowest sole point over the last frame before contact (m/s), and its mean while the
                sole is between --touch and 5 cm
  stop          frames from the contact frame until the sole centre moves slower than 0.1 m/s

usage (retargeting python, it has mujoco):
  python measure_reference_feet.py --mjcf MODEL.xml REF.npz [REF.npz ...] [--json OUT.json] [--events]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def savgol(x: np.ndarray, win: int = 11, order: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing along axis 0 with edge padding (no scipy needed)."""
    if len(x) < win:
        return x.copy()
    half = win // 2
    t = np.arange(-half, half + 1)
    coef = np.linalg.pinv(np.vander(t, order + 1, increasing=True))[0]
    pad = np.concatenate([np.repeat(x[:1], half, 0), x, np.repeat(x[-1:], half, 0)])
    return np.stack([np.tensordot(coef, pad[i : i + win], axes=(0, 0)) for i in range(len(x))])


def sole_points(model: mujoco.MjModel, body: int):
    """Local (centre, radius) pairs whose lowest points span the sole of this body."""
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
            continue
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        rot = rot.reshape(3, 3)
        pos, size, kind = model.geom_pos[g], model.geom_size[g], int(model.geom_type[g])
        if kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            for s in (-1.0, 1.0):
                pts.append((pos + rot @ np.array([0.0, 0.0, s * size[1]]), size[0]))
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            pts.append((pos.copy(), size[0]))
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append((pos + rot @ (size * np.array([sx, sy, sz])), 0.0))
        elif kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = model.geom_dataid[g]
            verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            for v in verts[:: max(1, len(verts) // 400)]:
                pts.append((pos + rot @ v, 0.0))
    centres = np.array([p for p, _ in pts])
    radii = np.array([r for _, r in pts])
    # keep the points that can touch a flat floor: within 2 mm of the lowest local z
    low = centres[:, 2] - radii
    keep = low < low.min() + 0.002
    return centres[keep], radii[keep]


def runs(mask: np.ndarray, gap: int, min_run: int):
    m = mask.copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            m[a:b] = True
    out, start = [], None
    for i, v in enumerate(m):
        if v and start is None:
            start = i
        if start is not None and (not v or i == len(m) - 1):
            end = i if v else i - 1
            if end - start + 1 >= min_run:
                out.append((start, end))
            start = None
    return out


def analyse(path: Path, model: mujoco.MjModel, a) -> dict:
    d = np.load(path, allow_pickle=True)
    names = [str(n) for n in d["joint_names"]]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    q = d["joint_pos"]
    T = len(q)
    data = mujoco.MjData(model)
    adr = [model.jnt_qposadr[model.joint(n).id] for n in names]
    feet = {s: model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
    sole = {s: sole_points(model, b) for s, b in feet.items()}
    pos = {s: np.zeros((T, 3)) for s in feet}
    rot = {s: np.zeros((T, 3, 3)) for s in feet}
    root = np.zeros((T, 3))
    for t in range(T):
        data.qpos[:7] = q[t, :7]
        data.qpos[adr] = q[t, 7:]
        mujoco.mj_kinematics(model, data)
        root[t] = data.qpos[:3]
        for s, b in feet.items():
            pos[s][t] = data.xpos[b]
            rot[s][t] = data.xmat[b].reshape(3, 3)
    res = {"file": str(path), "frames": T, "fps": fps, "feet": {}}
    acc = np.diff(root, 2, axis=0) * fps * fps
    res["root_acc_max"] = float(np.abs(acc).max()) if T > 2 else 0.0
    res["root_acc_p99"] = float(np.percentile(np.linalg.norm(acc, axis=1), 99)) if T > 2 else 0.0
    for s in feet:
        c, r = sole[s]
        world = pos[s][:, None, :] + np.einsum("tij,pj->tpi", rot[s], c)  # T, P, 3
        bottom = world[:, :, 2] - r[None, :]
        low = bottom.min(1)
        centre_local = np.append(c[:, :2].mean(0), (c[:, 2] - r).min())
        centre = pos[s] + np.einsum("tij,j->ti", rot[s], centre_local)
        speed = np.linalg.norm(np.gradient(savgol(centre, 9, 2), axis=0), axis=1) * fps
        toe_up = np.degrees(np.arcsin(np.clip(rot[s][:, 2, 0], -1, 1)))  # foot x axis pointing up
        roll = np.degrees(np.arcsin(np.clip(rot[s][:, 2, 1], -1, 1)))  # foot y (left) axis pointing up
        tilt = np.degrees(np.arccos(np.clip(rot[s][:, 2, 2], -1, 1)))
        yaw = np.degrees(np.unwrap(np.arctan2(rot[s][:, 1, 0], rot[s][:, 0, 0])))
        stance = runs((low < a.contact) & (speed < a.v_slow), a.gap, a.min_run)
        phases, events = [], []
        for i, (lo, hi) in enumerate(stance):
            sl = slice(lo, hi + 1)
            hp_p = toe_up[sl] - savgol(toe_up[sl])
            hp_r = roll[sl] - savgol(roll[sl])
            phases.append(dict(
                start=lo, end=hi, tilt_med=float(np.median(tilt[sl])), tilt_max=float(tilt[sl].max()),
                wobble_pitch=float(np.ptp(toe_up[sl])), wobble_roll=float(np.ptp(roll[sl])),
                shake=float(np.sqrt(np.mean(hp_p**2 + hp_r**2))),
                low_min=float(low[sl].min() * 1e3), low_max=float(low[sl].max() * 1e3),
                slide=float(np.linalg.norm(centre[sl, :2] - np.median(centre[sl, :2], axis=0), axis=1).max() * 1e3),
                pos_shake=float(np.sqrt(np.mean(np.sum((centre[sl] - savgol(centre[sl])) ** 2, axis=1))) * 1e3),
                yaw=float(np.ptp(yaw[sl])),
            ))
            prev_end = stance[i - 1][1] if i else 0
            if lo - prev_end < 3 or low[prev_end:lo].max() < a.swing_min:
                continue
            apex = prev_end + int(np.argmax(low[prev_end:lo]))
            below = np.flatnonzero(low[apex : hi + 1] < a.touch)
            if not len(below):
                continue
            k = apex + int(below[0])
            band = [j for j in range(apex, k) if a.touch <= low[j] < 0.05]
            vz_last = (low[k] - low[k - 1]) * fps
            still = np.flatnonzero(speed[k : hi + 1] < 0.1)
            part = ("toe" if toe_up[k] < -a.flat else "heel" if toe_up[k] > a.flat else "") + \
                   ("+left edge" if roll[k] < -a.flat else "+right edge" if roll[k] > a.flat else "")
            events.append(dict(
                frame=k, apex_frame=apex, apex_cm=float(low[apex] * 100), toe_up=float(toe_up[k]), roll=float(roll[k]),
                tilt=float(tilt[k]), edge=part.strip("+") or "flat", spread=float(np.ptp(bottom[k]) * 1e3),
                vz_last=float(vz_last), vz_band=float(np.mean(np.diff(low)[[j for j in band]] * fps)) if band else float("nan"),
                stop=int(still[0]) if len(still) else -1,
            ))
        in_stance = np.zeros(T, bool)
        for lo, hi in stance:
            in_stance[lo : hi + 1] = True
        res["feet"][s] = dict(
            stance_frames=int(in_stance.sum()), phases=phases, touchdowns=events,
            below_5mm=int((low < -0.005).sum()), low_min=float(low.min() * 1e3),
        )
    return res


def table(results, show_events: bool) -> None:
    print(f"{'reference':44s} {'foot':5s} {'stance':>6s} | {'tilt med/max':>12s} | {'wobble p/r max':>14s} | {'shake deg/mm':>12s} | "
          f"{'low min/max mm':>14s} | {'slide max mm':>12s} | {'yaw max':>7s} | {'touchdowns: tilt max, edge landings, vz':>40s}")
    for r in results:
        label = "/".join(Path(r["file"]).parts[-2:])[-44:]
        for s, f in r["feet"].items():
            p, e = f["phases"], f["touchdowns"]
            if not p:
                print(f"{label:44s} {s:5s} {'0':>6s} | no stance")
                continue
            w = np.array([x["end"] - x["start"] + 1 for x in p], float)
            edge = [x for x in e if x["edge"] != "flat"]
            td = (f"{len(e)} td, tilt max {max(x['tilt'] for x in e):4.1f}, edge {len(edge)}, "
                  f"vz last {min(x['vz_last'] for x in e):5.2f}") if e else "0 td"
            print(f"{label:44s} {s:5s} {int(w.sum()):6d} | {np.average([x['tilt_med'] for x in p], weights=w):5.1f}/{max(x['tilt_max'] for x in p):5.1f}  | "
                  f"{max(x['wobble_pitch'] for x in p):6.1f}/{max(x['wobble_roll'] for x in p):5.1f}   | "
                  f"{np.sqrt(np.average([x['shake']**2 for x in p], weights=w)):5.2f}/{np.sqrt(np.average([x['pos_shake']**2 for x in p], weights=w)):5.2f}  | "
                  f"{min(x['low_min'] for x in p):6.1f}/{max(x['low_max'] for x in p):5.1f}   | {max(x['slide'] for x in p):12.0f} | "
                  f"{max(x['yaw'] for x in p):7.1f} | {td}")
        print(f"{'':44s} root acc max {r['root_acc_max']:.1f} m/s2 (p99 {r['root_acc_p99']:.1f})")
        if show_events:
            for s, f in r["feet"].items():
                for x in f["touchdowns"]:
                    print(f"      {s:5s} td frame {x['frame']:4d}: apex {x['apex_cm']:5.1f} cm, toe_up {x['toe_up']:6.1f}, roll {x['roll']:6.1f}, "
                          f"tilt {x['tilt']:5.1f} deg ({x['edge']}), spread {x['spread']:5.1f} mm, vz last {x['vz_last']:5.2f} "
                          f"(band {x['vz_band']:5.2f}) m/s, stops after {x['stop']} frames")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--contact", type=float, default=0.015, help="lowest sole point below this is on the floor (m)")
    ap.add_argument("--touch", type=float, default=0.005, help="contact frame of a touchdown: lowest sole point below this (m)")
    ap.add_argument("--v-slow", type=float, default=0.25, help="sole centre slower than this is standing (m/s)")
    ap.add_argument("--gap", type=int, default=2)
    ap.add_argument("--min-run", type=int, default=6)
    ap.add_argument("--swing-min", type=float, default=0.03)
    ap.add_argument("--flat", type=float, default=3.0, help="sole pitch / roll within this is a flat landing (deg)")
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(a.mjcf)
    results = [analyse(Path(p), model, a) for p in a.refs]
    table(results, a.events)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
