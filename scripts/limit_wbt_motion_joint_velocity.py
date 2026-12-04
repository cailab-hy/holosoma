#!/usr/bin/env python3
"""Limit the joint speeds of a whole-body-tracking motion clip to the robot's velocity limits.

Retargeting does not look at actuator speed, so a clip can ask for more than a joint can do
(X2 Ultra kick2: right knee 15.1 rad/s against a limit of 11.9 rad/s). The simulator clamps
the joint speed, so such frames cannot be tracked however good the policy is.

For every joint whose frame-to-frame speed exceeds ``ratio * velocity limit``, the joint
trajectory is replaced, in a window around the violation, by the closest trajectory (least
squares, plus a penalty on the acceleration of the change) that respects the bound. The joint
starts moving a little earlier and arrives a little later; the frame count, the root and all
other joints are untouched.

Body poses and velocities are recomputed with MuJoCo the way convert_data_format_mj.py does.
They are updated by the difference between the forward kinematics of the new and of the old
joint trajectory, so whatever the edit does not reach stays bit-identical, also when the
model's inertials changed after the clip was converted.

Run in the retargeting environment (mujoco, cvxpy):
  python scripts/limit_wbt_motion_joint_velocity.py MOTION.npz \
      --mjcf src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml \
      --urdf src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf -o OUT.npz
  python scripts/limit_wbt_motion_joint_velocity.py MOTION.npz --mjcf ... --urdf ... --dry-run
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET

import numpy as np

ROOT_QPOS = 7  # free joint: position (3) + quaternion (4)
ROOT_QVEL = 6
BODY_KEYS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
TOLERANCE = 1e-6  # relative slack on the bound, so an already limited clip is left alone


def urdf_velocity_limits(urdf, joint_names):
    limits = {}
    for joint in ET.parse(urdf).getroot().iter("joint"):
        limit = joint.find("limit")
        if limit is not None and limit.get("velocity") is not None:
            limits[joint.get("name")] = float(limit.get("velocity"))
    missing = [n for n in joint_names if n not in limits]
    if missing:
        raise ValueError(f"no velocity limit in {urdf} for: {missing}")
    return np.array([limits[n] for n in joint_names])


def violation_windows(q, bound, window):
    """Frame ranges [a, b] around the steps faster than `bound` (rad per frame), merged if they overlap."""
    bad = np.nonzero(np.abs(np.diff(q)) > bound * (1 + TOLERANCE))[0]
    ranges = []
    for i in bad:
        a, b = max(i - window, 0), min(i + 1 + window, len(q) - 1)
        if ranges and a <= ranges[-1][1]:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    return ranges


def limit_window(q, bound, lower, upper, smooth):
    """Closest trajectory to `q` whose steps stay within `bound`; both end frames are kept."""
    import cvxpy as cp

    x = cp.Variable(len(q))
    change = x - q
    constraints = [cp.abs(cp.diff(x)) <= bound, change[0] == 0, change[-1] == 0, x >= lower, x <= upper]
    objective = cp.sum_squares(change) + smooth * cp.sum_squares(cp.diff(change, 2))
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"velocity-limit QP did not solve: {problem.status}")
    out = np.asarray(x.value)
    out[0], out[-1] = q[0], q[-1]
    return out


def forward_kinematics(model, qpos, qvel):
    """Body poses and world velocities per frame, as convert_data_format_mj.py logs them."""
    import mujoco

    data = mujoco.MjData(model)
    out = {k: [] for k in BODY_KEYS}
    velocity = np.zeros((model.nbody, 6))
    for frame_qpos, frame_qvel in zip(qpos, qvel):
        data.qpos[:] = frame_qpos
        data.qvel[:] = frame_qvel
        mujoco.mj_forward(model, data)
        for body in range(model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity[body], 0)
        out["body_pos_w"].append(data.xpos.copy())
        out["body_quat_w"].append(data.xquat.copy())
        out["body_lin_vel_w"].append(velocity[:, 3:6].copy())
        out["body_ang_vel_w"].append(velocity[:, 0:3].copy())
    return {k: np.stack(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("motion")
    ap.add_argument("--mjcf", required=True, help="MuJoCo model the clip was converted with")
    ap.add_argument("--urdf", required=True, help="robot URDF with the joint velocity limits")
    ap.add_argument("-o", "--out", default=None, help="default: overwrite the input")
    ap.add_argument("--ratio", type=float, default=0.9, help="allowed share of the velocity limit")
    ap.add_argument("--window", type=int, default=15, help="frames edited before / after a violation")
    ap.add_argument("--smooth", type=float, default=10.0, help="weight on the acceleration of the change")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    import mujoco

    with np.load(a.motion, allow_pickle=False) as data:
        src = {k: np.array(data[k]) for k in data.files}
    if "object_pos_w" in src:
        raise ValueError("clips with an object are not supported")
    joint_names = [str(n) for n in src["joint_names"]]
    body_names = [str(n) for n in src["body_names"]]
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])

    model = mujoco.MjModel.from_xml_path(a.mjcf)
    model_joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)][1:]
    model_bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    assert model_joints == joint_names, "joint order of the model and the clip differ"
    assert model_bodies == body_names, "body order of the model and the clip differ"
    limits = urdf_velocity_limits(a.urdf, joint_names)

    qpos, qvel = src["joint_pos"].copy(), src["joint_vel"].copy()
    print(f"[vel-limit] {a.motion}  frames={len(qpos)}  fps={1 / dt:.0f}  bound={a.ratio:.2f} x velocity limit")
    edited = []
    for j, name in enumerate(joint_names):
        q = src["joint_pos"][:, ROOT_QPOS + j]
        bound = a.ratio * limits[j] * dt
        ranges = violation_windows(q, bound, a.window)
        if not ranges:
            continue
        new = q.copy()
        lower, upper = model.jnt_range[j + 1]
        for first, last in ranges:
            new[first : last + 1] = limit_window(q[first : last + 1], bound, lower, upper, a.smooth)
        assert np.abs(np.diff(new)).max() <= bound * (1 + TOLERANCE), f"{name}: bound not met"
        qpos[:, ROOT_QPOS + j] = new
        # same finite difference as the converter; adding the difference keeps untouched frames bit-identical
        qvel[:, ROOT_QVEL + j] += np.gradient(new, dt) - np.gradient(q, dt)
        changed = np.nonzero(np.abs(new - q) > np.radians(0.1))[0]
        peak = int(np.abs(new - q).argmax())
        print(
            f"  {name}: limit {limits[j]:.2f} rad/s, max speed {np.abs(np.diff(q)).max() / dt:.2f} -> "
            f"{np.abs(np.diff(new)).max() / dt:.2f} rad/s; frames over the bound {int((np.abs(np.diff(q)) > bound).sum())}; "
            f"changed by more than 0.1 deg in frames {changed.min()}-{changed.max()}, "
            f"at most {np.degrees(np.abs(new - q).max()):.2f} deg (frame {peak}); "
            f"max acceleration {np.abs(np.diff(q, 2)).max() / dt**2:.0f} -> {np.abs(np.diff(new, 2)).max() / dt**2:.0f} rad/s^2"
        )
        edited.append(name)
    if not edited:
        print("[vel-limit] every joint is within the bound: nothing to do")
        return 0

    old = forward_kinematics(model, src["joint_pos"], src["joint_vel"])
    new = forward_kinematics(model, qpos, qvel)
    for key in ("body_pos_w", "body_quat_w"):
        assert np.abs(old[key] - src[key]).max() < 1e-9, f"{key}: the model does not reproduce the clip"
    out = dict(src)
    out["joint_pos"], out["joint_vel"] = qpos, qvel
    for key in BODY_KEYS:
        out[key] = src[key] + (new[key] - old[key])

    moved = np.linalg.norm(out["body_pos_w"] - src["body_pos_w"], axis=-1)
    frames = np.nonzero(np.abs(qpos - src["joint_pos"]).max(axis=1) > 0)[0]
    frame, body = np.unravel_index(moved.argmax(), moved.shape)
    print(f"  frames with a changed joint angle: {frames.min()}-{frames.max()} ({len(frames)} of {len(qpos)})")
    print(f"  largest body displacement: {moved.max() * 100:.1f} cm ({body_names[body]}, frame {frame})")
    untouched = np.ones(len(qpos), bool)
    untouched[max(frames.min() - 1, 0) : frames.max() + 2] = False
    for key in ("joint_pos", "joint_vel", *BODY_KEYS):
        assert np.array_equal(out[key][untouched], src[key][untouched]), f"{key} changed outside the edit"
    assert np.array_equal(out["joint_pos"][:, :ROOT_QPOS], src["joint_pos"][:, :ROOT_QPOS]), "root moved"
    print("[vel-limit] invariants OK (root and all frames outside the edit unchanged)")

    if a.dry_run:
        print("[vel-limit] dry-run: nothing written")
        return 0
    dest = a.out or a.motion
    np.savez(dest, **out)
    print(f"[vel-limit] wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
