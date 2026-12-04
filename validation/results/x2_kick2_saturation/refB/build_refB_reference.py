#!/usr/bin/env python3
"""Reference B for X2 kick2: smaller stance-foot slide after kick 1 and a smaller second kick.

1. Stance-foot slide (clip frames 114-128). The retarget presses a LAFAN skip flat onto the floor: the right (stance)
   foot slides ~0.29 m backward on its toe at up to 2.3 m/s while the torso moves 0.10 m. The right ankle's horizontal
   displacement from frame 114 is scaled by SLIDE_SCALE (height and orientation kept); the remaining offset is carried
   while the foot is planted (frames 128-149) and removed while it is in the air during the next right step (lift-off
   ~149, touch-down ~170), which runs almost opposite to the slide and becomes that much shorter. The right leg joints
   are re-solved by inverse kinematics for the ankle pose; the root and all other joints are untouched.
2. Kick 2 (right leg, frames ~205-244): the right hip / knee joints are blended toward the straight line between frames
   188 and 262 so the kick apex drops to KICK2_RATIO of its height (as in pilot A, without pilot A's kick-1 edits).
   Unlike pilot A, the blend weight follows the clearance of the lowest right-foot contact marker above its floor level
   (0 below 1 cm, full above 12 cm), so the foot is not moved while its toe or heel is on or near the floor (pilot A
   pushed the toe 1.5-2.5 cm into the floor at lift-off).
Body states are updated by the forward-kinematics difference, as in scripts/limit_wbt_motion_joint_velocity.py.

Retargeting environment (mujoco):
  python build_refB_reference.py IN.npz OUT.npz --mjcf src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from limit_wbt_motion_joint_velocity import BODY_KEYS, ROOT_QPOS, ROOT_QVEL, forward_kinematics  # noqa: E402

RIGHT_LEG = ["right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
             "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"]
KICK2_LEG = ["right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint"]


def cosine_ramp(n, a, b):
    """0 before frame a, 1 after frame b, raised cosine in between."""
    t = np.clip((np.arange(n) - a) / float(b - a), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def smooth_window(n, a, b, core_a, core_b):
    return cosine_ramp(n, a, core_a) * (1.0 - cosine_ramp(n, core_b, b))


def solve_ankle_ik(model, data, qpos, cols, body, target_pos, target_quat, iters=100, damping=1e-4):
    """Damped least squares on the 6 right-leg joints for the ankle position and orientation; root fixed."""
    q = qpos.copy()
    dofs = [model.jnt_dofadr[model.joint(name).id] for name in RIGHT_LEG]
    lo = model.jnt_range[[model.joint(name).id for name in RIGHT_LEG], 0]
    hi = model.jnt_range[[model.joint(name).id for name in RIGHT_LEG], 1]
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    err = np.zeros(6)
    for _ in range(iters):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
        err[:3] = target_pos - data.xpos[body]
        cur = data.xquat[body].copy(); neg = np.zeros(4); mujoco.mju_negQuat(neg, cur)
        dq = np.zeros(4); mujoco.mju_mulQuat(dq, target_quat, neg)
        rv = np.zeros(3); mujoco.mju_quat2Vel(rv, dq, 1.0); err[3:] = rv
        if np.linalg.norm(err[:3]) < 1e-6 and np.linalg.norm(err[3:]) < 1e-5:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, body)
        J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
        step = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        q[cols] = np.clip(q[cols] + step, lo, hi)
    return q, float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion"); ap.add_argument("out"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--slide-scale", type=float, default=0.4)
    ap.add_argument("--slide", type=int, nargs=2, default=[114, 128], help="first / last frame of the slide")
    ap.add_argument("--step", type=int, nargs=2, default=[150, 170], help="frames over which the offset is removed (foot in the air)")
    ap.add_argument("--kick2-ratio", type=float, default=0.76)
    ap.add_argument("--kick2-window", type=int, nargs=4, default=[188, 262, 203, 247])
    ap.add_argument("--clearance", type=float, nargs=2, default=[0.01, 0.12],
                    help="kick-2 edit weight ramps from 0 to 1 between these right-foot clearances (m)")
    a = ap.parse_args()

    src = {k: np.array(v) for k, v in np.load(a.motion, allow_pickle=False).items()}
    names = [str(n) for n in src["joint_names"]]; bodies = [str(n) for n in src["body_names"]]
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])
    model = mujoco.MjModel.from_xml_path(a.mjcf); data = mujoco.MjData(model)
    assert [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)][1:] == names
    q0 = src["joint_pos"].copy(); n = len(q0)
    ankle_body = model.body("right_ankle_roll_link").id
    ankle_idx = bodies.index("right_ankle_roll_link")
    fk0 = forward_kinematics(model, q0, np.zeros((n, model.nv)))
    p0, r0 = fk0["body_pos_w"][:, ankle_body], fk0["body_quat_w"][:, ankle_body]
    assert np.abs(p0 - src["body_pos_w"][:, ankle_idx]).max() < 1e-6

    # 1. stance-foot slide
    s0, s1 = a.slide; t0, t1 = a.step
    offset = np.zeros((n, 2))
    full = (1.0 - a.slide_scale) * (p0[np.minimum(np.arange(n), s1), :2] - p0[s0, :2])
    offset[s0:] = full[s0:]
    offset *= (1.0 - cosine_ramp(n, t0, t1))[:, None]
    q = q0.copy(); cols = [ROOT_QPOS + names.index(j) for j in RIGHT_LEG]
    worst_p = worst_r = 0.0
    for f in np.nonzero(np.linalg.norm(offset, axis=1) > 1e-9)[0]:
        target = p0[f].copy(); target[:2] -= offset[f]
        q[f], ep, er = solve_ankle_ik(model, data, q0[f], cols, ankle_body, target, r0[f])
        worst_p, worst_r = max(worst_p, ep), max(worst_r, er)
    d128 = np.linalg.norm(p0[s1, :2] - p0[s0, :2])
    print(f"[refB] slide frames {s0}-{s1}: {d128:.3f} m -> {a.slide_scale * d128:.3f} m; offset removed in frames {t0}-{t1}; "
          f"IK residual max {1000 * worst_p:.2f} mm / {np.degrees(worst_r):.3f} deg")

    # 2. second kick
    A, B, CA, CB = a.kick2_window
    markers = [bodies.index(f"right_foot_contact_{i}") for i in range(1, 6)] + [bodies.index("right_foot_front")]
    lowest = src["body_pos_w"][:, markers, 2].min(axis=1)
    clearance = lowest - np.median(lowest[lowest < np.percentile(lowest, 40)])  # floor level of the markers
    lift = np.clip((clearance - a.clearance[0]) / (a.clearance[1] - a.clearance[0]), 0.0, 1.0)
    w = smooth_window(n, A, B, CA, CB) * (0.5 - 0.5 * np.cos(np.pi * lift))
    kcols = [ROOT_QPOS + names.index(j) for j in KICK2_LEG]
    floor = p0[:, 2].min()
    base = {c: np.interp(np.arange(n), [A, B], [q[A, c], q[B, c]]) for c in kcols}

    def scaled(lam):
        out = q.copy()
        for c in kcols:
            out[:, c] = base[c] + (1 - (1 - lam) * w) * (q[:, c] - base[c])
        return out

    def apex(qq):
        fk = forward_kinematics(model, qq[CA:CB + 1], np.zeros((CB + 1 - CA, model.nv)))
        return (fk["body_pos_w"][:, ankle_body, 2] - floor).max()

    h0 = apex(q); lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if apex(scaled(mid)) > a.kick2_ratio * h0: hi = mid
        else: lo = mid
    q = scaled(0.5 * (lo + hi))
    print(f"[refB] kick-2 apex {h0:.3f} m -> {apex(q):.3f} m (blend factor {0.5 * (lo + hi):.3f})")

    assert np.array_equal(q[:, :ROOT_QPOS], q0[:, :ROOT_QPOS]), "root moved"
    changed = [names[j] for j in range(len(names)) if not np.array_equal(q[:, ROOT_QPOS + j], q0[:, ROOT_QPOS + j])]
    assert set(changed) <= set(RIGHT_LEG), changed
    qvel = src["joint_vel"].copy()
    for j in range(len(names)):
        qvel[:, ROOT_QVEL + j] += np.gradient(q[:, ROOT_QPOS + j], dt) - np.gradient(q0[:, ROOT_QPOS + j], dt)
    old = forward_kinematics(model, q0, src["joint_vel"]); new = forward_kinematics(model, q, qvel)
    out = dict(src); out["joint_pos"], out["joint_vel"] = q, qvel
    for k in BODY_KEYS:
        out[k] = src[k] + (new[k] - old[k])
    np.savez(a.out, **out)
    print(f"[refB] changed joints: {changed}; wrote {a.out}")


if __name__ == "__main__":
    main()
