#!/usr/bin/env python3
"""How deep does each largebox reference bend? G1 reference vs X2 original vs X2 cap24/22/20.

Per frame (training MJCFs, contacts off, static = qvel = qacc = 0):
  lean      torso_link z axis vs vertical (deg)        pelvis    pelvis z axis vs vertical (deg)
  fold      angle between torso z axis and the mean thigh direction (hip -> knee), 180 = straight body (deg)
  waist     waist_pitch_joint (deg)                    hip/knee  mean of left/right hip_pitch / knee joint (deg)
  hand      lowest elbow/wrist/hand collision geom above the floor (cm), and as % of the standing pelvis height
  pelv_h    pelvis height as % of the standing pelvis height (all joints 0, feet on the floor)
  load      static gravity torque on waist_pitch_joint (Nm) and as % of the joint's effort limit
Frames are compared by index: both clips are the same 325-frame retarget of sub3_largebox_003 at 50 Hz.

usage (retargeting python, repo root): python validation/results/x2_largebox_reference_fix/compare_g1_reference.py
"""

from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
XML = {"g1": "src/holosoma/holosoma/data/robots/g1/g1_29dof.xml", "x2": "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"}
CLIPS = {
    "G1": ("g1", "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"),
    "X2 orig": ("x2", str(HERE / "sub3_largebox_003_mj.orig.npz")),
    "X2 cap24": ("x2", str(HERE / "cap24/sub3_largebox_003_mj.npz")),
    "X2 cap22": ("x2", str(HERE / "cap22/sub3_largebox_003_mj.npz")),
    "X2 cap20": ("x2", str(HERE / "cap20/sub3_largebox_003_mj.npz")),
    "X2 orig fixed": ("x2", str(HERE / "feetcom/orig_fixed/sub3_largebox_003_mj.npz")),
    "X2 cap22 fixed": ("x2", str(HERE / "feetcom/cap22_fixed/sub3_largebox_003_mj.npz")),
}
WINDOWS = {"stoop1 deep 15-74": (15, 75), "stoop2 deep 240-299": (240, 300), "carry 115-195": (115, 196)}


def load(robot):
    spec = mujoco.MjSpec.from_file(XML[robot])
    for p in list(spec.pairs):
        spec.delete(p)
    for e in list(spec.excludes):
        spec.delete(e)
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m, mujoco.MjData(m)


def lowest(m, d, g):
    p, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return p[2] - abs(R[2, 2]) * s[1] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return p[2] - np.abs(R[2]) @ s
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return p[2] - abs(R[2, 2]) * s[1] - s[0] * np.sqrt(max(0.0, 1 - R[2, 2] ** 2))
    return p[2] - m.geom_rbound[g]


def ids(m, kind, names):
    return [mujoco.mj_name2id(m, kind, n) for n in names]


def analyse(robot, path):
    m, d = load(robot)
    J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
    bn = lambda g: mujoco.mj_id2name(m, B, m.geom_bodyid[g])
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    arm = [g for g in col if any(k in bn(g) for k in ("elbow", "wrist", "hand"))]
    sole = [g for g in col if "ankle_roll" in bn(g)]
    torso, pelvis = ids(m, B, ["torso_link", "pelvis"])
    hips = ids(m, B, ["left_hip_pitch_link", "right_hip_pitch_link"])
    knees = ids(m, B, ["left_knee_link", "right_knee_link"])
    wp = ids(m, J, ["waist_pitch_joint"])[0]
    qa = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, J, n)]
    hipq = [qa("left_hip_pitch_joint"), qa("right_hip_pitch_joint")]
    kneeq = [qa("left_knee_joint"), qa("right_knee_joint")]
    effort = m.jnt_actfrcrange[wp][1]
    # standing pelvis height: all joints 0, lowest sole on the floor
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_kinematics(m, d)
    stand = d.xpos[pelvis][2] - min(lowest(m, d, g) for g in sole)
    q = np.load(path)["joint_pos"].astype(float)
    rows = []
    for t in range(len(q)):
        d.qpos[:] = q[t]
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)
        floor = 0.0
        tz = d.xmat[torso].reshape(3, 3)[:, 2]
        pz = d.xmat[pelvis].reshape(3, 3)[:, 2]
        thigh = np.mean([d.xpos[k] - d.xpos[h] for h, k in zip(hips, knees)], axis=0)
        thigh /= np.linalg.norm(thigh)
        hand = min(lowest(m, d, g) for g in arm) - floor
        rows.append(dict(
            lean=np.degrees(np.arccos(np.clip(tz[2], -1, 1))),
            pelvis=np.degrees(np.arccos(np.clip(pz[2], -1, 1))),
            fold=np.degrees(np.arccos(np.clip(tz @ -thigh, -1, 1))),
            waist=np.degrees(q[t, m.jnt_qposadr[wp]]),
            hip=np.degrees(np.mean(q[t, hipq])),
            knee=np.degrees(np.mean(q[t, kneeq])),
            hand=hand * 100,
            hand_rel=100 * hand / stand,
            pelv_h=100 * (d.xpos[pelvis][2] - min(lowest(m, d, g) for g in sole)) / stand,
            load=abs(d.qfrc_inverse[m.jnt_dofadr[wp]]),
            load_rel=100 * abs(d.qfrc_inverse[m.jnt_dofadr[wp]]) / effort,
        ))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}, stand, effort


def main():
    res = {}
    for name, (robot, path) in CLIPS.items():
        res[name], stand, effort = analyse(robot, path)
        print(f"{name:9s} standing pelvis height {stand*100:.1f} cm, waist effort {effort:.0f} Nm")
    cols = [("lean", "lean max/mean deg", "{:5.0f}/{:3.0f}", lambda v: (v.max(), v.mean())),
            ("fold", "fold min deg", "{:5.0f}", lambda v: (v.min(),)),
            ("pelvis", "pelvis tilt max", "{:5.0f}", lambda v: (v.max(),)),
            ("waist", "waist max deg", "{:5.1f}", lambda v: (v.max(),)),
            ("hip", "hip pitch min", "{:6.0f}", lambda v: (v.min(),)),
            ("knee", "knee max", "{:5.0f}", lambda v: (v.max(),)),
            ("hand", "hand min cm", "{:6.1f}", lambda v: (v.min(),)),
            ("hand_rel", "hand min %stand", "{:6.0f}", lambda v: (v.min(),)),
            ("pelv_h", "pelvis h min %", "{:5.0f}", lambda v: (v.min(),)),
            ("load", "load max Nm", "{:5.1f}", lambda v: (v.max(),)),
            ("load_rel", "load max %effort", "{:5.0f}", lambda v: (v.max(),))]
    for w, (a, b) in WINDOWS.items():
        print(f"\n== {w}")
        print(f"{'':9s} " + " | ".join(c[1] for c in cols))
        for name, r in res.items():
            print(f"{name:9s} " + " | ".join(c[2].format(*c[3](r[c[0]][a:b])).rjust(len(c[1])) for c in cols))
    print("\n== lean (deg) / hand height (% of standing pelvis height), every 10th frame")
    print("frame " + " ".join(f"{n:>13s}" for n in res))
    for t in range(0, 325, 10):
        print(f"{t:5d} " + " ".join(f"{r['lean'][t]:5.0f} / {r['hand_rel'][t]:4.0f}%" for r in res.values()))


if __name__ == "__main__":
    main()
