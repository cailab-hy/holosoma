#!/usr/bin/env python3
"""How one X2 largebox reference differs from another, in degrees and centimetres (2026-12-10).

Reads only the clips (joint_pos, body_pos_w, body_quat_w); nothing is imported from the builders.
Per pair NEW vs REF: largest joint changes (deg, frame), root / pelvis / torso / hand position change (cm), and the
means over the two deep parts (frames 15-74 and 240-299) of the trunk lean, pelvis tilt, key joints and heights.
Also an all-pairs self-collision scan of each clip on the training MJCF capsules (non-adjacent bodies).

usage (retargeting python, repo root):
  python -B compare_motion.py NAME=CLIP.npz [...] --pairs NEW:REF [NEW:REF ...] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

TRAIN_MJCF = "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"
HOLD = {"hold1 f15-74": (15, 75), "hold2 f240-299": (240, 300)}
SEG = {"stoop1 f0-104": (0, 105), "carry f105-209": (105, 210), "stoop2 f210-324": (210, 325)}
JOINTS = ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint",
          "right_ankle_pitch_joint", "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint", "left_shoulder_pitch_joint",
          "right_shoulder_pitch_joint", "left_elbow_joint", "right_elbow_joint")
BODIES = ("pelvis", "torso_link", "left_hand_tcp", "right_hand_tcp")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        c = {k: np.array(f[k]) for k in f.files}
    c["jn"] = [str(n) for n in c["joint_names"]]
    c["bn"] = [str(n) for n in c["body_names"]]
    return c


def zaxis_angle(quat_wxyz):
    w, x, y, z = np.moveaxis(quat_wxyz, -1, 0)
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))  # R[2, 2]


def posture(c):
    out = {"lean": zaxis_angle(c["body_quat_w"][:, c["bn"].index("torso_link")]),
           "pelvis_tilt": zaxis_angle(c["body_quat_w"][:, c["bn"].index("pelvis")])}
    for j in JOINTS:
        out[j] = np.degrees(c["joint_pos"][:, 7 + c["jn"].index(j)])
    for b in BODIES:
        out[f"{b}_z_cm"] = c["body_pos_w"][:, c["bn"].index(b), 2] * 100
    return out


def pair(new, ref):
    r = {}
    dq = np.degrees(np.abs(new["joint_pos"][:, 7:] - ref["joint_pos"][:, 7:]))
    order = np.argsort(-dq.max(0))[:10]
    r["joint_change_max_deg"] = {new["jn"][j]: [round(float(dq[:, j].max()), 1), int(dq[:, j].argmax())] for j in order}
    for name, (a, b) in SEG.items():
        r[f"joint_change_max_deg {name}"] = {new["jn"][j]: round(float(dq[a:b, j].max()), 1) for j in np.argsort(-dq[a:b].max(0))[:5]}
    dr = (new["joint_pos"][:, :3] - ref["joint_pos"][:, :3]) * 100
    r["root_change_cm_max"] = round(float(np.linalg.norm(dr, axis=1).max()), 1)
    r["root_change_cm_max_xyz"] = [round(float(v), 1) for v in np.abs(dr).max(0)]
    for b in BODIES:
        d = np.linalg.norm(new["body_pos_w"][:, new["bn"].index(b)] - ref["body_pos_w"][:, ref["bn"].index(b)], axis=-1) * 100
        r[f"{b}_move_cm_max"] = [round(float(d.max()), 1), int(d.argmax())]
        for name, (a, bb) in HOLD.items():
            r[f"{b}_move_cm_mean {name}"] = round(float(d[a:bb].mean()), 1)
    pn, pr = posture(new), posture(ref)
    for name, (a, b) in HOLD.items():
        r[f"means {name} [new, ref, new - ref]"] = {
            k: [round(float(pn[k][a:b].mean()), 1), round(float(pr[k][a:b].mean()), 1),
                round(float(pn[k][a:b].mean() - pr[k][a:b].mean()), 1)] for k in pn}
    for name, (a, b) in SEG.items():
        r[f"lean_max {name} [new, ref]"] = [round(float(pn["lean"][a:b].max()), 1), round(float(pr["lean"][a:b].max()), 1)]
    return r


def selfcollision(c, m):
    """Smallest distance between collision geoms of non-adjacent bodies (floor excluded), over all frames."""
    d = mujoco.MjData(m)
    col = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] != 0]
    pairs = []
    for i, g1 in enumerate(col):
        for g2 in col[i + 1:]:
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                continue
            pairs.append((g1, g2))
    best = (np.inf, None, None)
    neg = 0
    worst = {}
    for t, q in enumerate(c["joint_pos"]):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        hit = False
        for g1, g2 in pairs:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, None)
            if dist < best[0]:
                best = (dist, (m.geom(g1).name, m.geom(g2).name), t)
            if dist < 0:
                hit = True
                key = f"{m.geom(g1).name} / {m.geom(g2).name}"
                if key not in worst or dist < worst[key][0]:
                    worst[key] = (dist, t)
        neg += hit
    return {"min_mm": round(float(best[0] * 1000), 1), "pair": best[1], "frame": best[2], "frames_penetrating": neg,
            "penetrating_pairs": {k: [round(v[0] * 1000, 1), v[1]] for k, v in worst.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+", help="NAME=PATH.npz")
    ap.add_argument("--pairs", nargs="+", default=[], help="NEW:REF")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    clips = {}
    for item in a.clips:
        n, p = item.split("=", 1)
        clips[n] = load(p)
    m = mujoco.MjModel.from_xml_path(TRAIN_MJCF)
    out = {"selfcollision": {n: selfcollision(c, m) for n, c in clips.items()}, "pairs": {}}
    for pr in a.pairs:
        n, r = pr.split(":")
        out["pairs"][f"{n} vs {r}"] = pair(clips[n], clips[r])
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
