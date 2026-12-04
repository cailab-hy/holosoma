#!/usr/bin/env python3
"""Pilot A reference for X2 kick2: smaller second kick and joints pulled off their stops.

1. Kick 2 (right leg, clip frames ~205-244): the right hip / knee joints are blended toward the straight line between
   frames A and B, by a factor that reaches LAMBDA in the core of the kick, so the kick apex drops to ~0.76x its height.
   Root and the other joints are untouched, so the stance foot stays where it was.
2. Joints the reference presses into their stops are clipped inside them (left knee <= 2.30 rad, right hip roll
   <= 0.9 x 0.235, both ankle rolls within 0.9 x 0.262); the change is smoothed over 5 frames.
Body states are updated by the forward-kinematics difference, as in scripts/limit_wbt_motion_joint_velocity.py.
The velocity cap (ratio 0.8) is applied afterwards with that script.

Retargeting environment (mujoco):
  python build_pilotA_reference.py IN.npz OUT.npz --mjcf .../models/x2/x2_29dof.xml
"""
import argparse, sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from limit_wbt_motion_joint_velocity import BODY_KEYS, ROOT_QPOS, ROOT_QVEL, forward_kinematics  # noqa: E402

KICK_LEG = ["right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint"]
CLIPS = {"left_knee_joint": (None, 2.30), "right_hip_roll_joint": (None, 0.9 * 0.235),
         "left_ankle_roll_joint": (-0.9 * 0.262, 0.9 * 0.262), "right_ankle_roll_joint": (-0.9 * 0.2625, 0.9 * 0.2625)}


def smooth_window(n, a, b, core_a, core_b):
    """0 outside [a, b], 1 in [core_a, core_b], raised-cosine ramps in between."""
    w = np.zeros(n)
    for f in range(n):
        if core_a <= f <= core_b: w[f] = 1.0
        elif a < f < core_a: w[f] = 0.5 - 0.5 * np.cos(np.pi * (f - a) / (core_a - a))
        elif core_b < f < b: w[f] = 0.5 + 0.5 * np.cos(np.pi * (f - core_b) / (b - core_b))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion"); ap.add_argument("out"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--target-ratio", type=float, default=0.76, help="kick-2 apex height after / before")
    ap.add_argument("--window", type=int, nargs=4, default=[188, 262, 203, 247], help="a b core_a core_b (clip frames)")
    a = ap.parse_args()
    src = {k: np.array(v) for k, v in np.load(a.motion, allow_pickle=False).items()}
    names = [str(n) for n in src["joint_names"]]; bodies = [str(n) for n in src["body_names"]]
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])
    model = mujoco.MjModel.from_xml_path(a.mjcf)
    ankle = bodies.index("right_ankle_roll_link")
    q0 = src["joint_pos"].copy(); n = len(q0)
    floor = src["body_pos_w"][:, ankle, 2].min()
    A, B, CA, CB = a.window
    w = smooth_window(n, A, B, CA, CB)
    cols = [ROOT_QPOS + names.index(j) for j in KICK_LEG]

    def scaled(lam):
        q = q0.copy()
        for c in cols:
            base = np.interp(np.arange(n), [A, B], [q0[A, c], q0[B, c]])
            q[:, c] = base + (1 - (1 - lam) * w) * (q0[:, c] - base)
        return q

    def apex(q):
        fk = forward_kinematics(model, q, np.zeros((n, model.nv)))
        return (fk["body_pos_w"][CA:CB + 1, ankle, 2] - floor).max()

    h0 = apex(q0); lo, hi = 0.0, 1.0
    for _ in range(30):  # bisection on the blend factor
        mid = 0.5 * (lo + hi)
        if apex(scaled(mid)) > a.target_ratio * h0: hi = mid
        else: lo = mid
    lam = 0.5 * (lo + hi); q = scaled(lam)
    print(f"[pilotA] kick-2 apex {h0:.3f} m -> {apex(q):.3f} m (blend factor {lam:.3f})")

    for j, (low, high) in CLIPS.items():
        c = ROOT_QPOS + names.index(j)
        clipped = np.clip(q[:, c], -np.inf if low is None else low, np.inf if high is None else high)
        delta = np.convolve(clipped - q[:, c], np.ones(5) / 5, mode="same")
        new = np.clip(q[:, c] + delta, -np.inf if low is None else low, np.inf if high is None else high)
        print(f"[pilotA] {j}: frames changed {int((np.abs(new - q[:, c]) > 1e-6).sum())}, max change {np.degrees(np.abs(new - q[:, c]).max()):.2f} deg")
        q[:, c] = new

    qvel = src["joint_vel"].copy()
    for j in range(len(names)):
        c, v = ROOT_QPOS + j, ROOT_QVEL + j
        qvel[:, v] += np.gradient(q[:, c], dt) - np.gradient(q0[:, c], dt)
    old = forward_kinematics(model, q0, src["joint_vel"]); new = forward_kinematics(model, q, qvel)
    assert np.abs(old["body_pos_w"] - src["body_pos_w"]).max() < 1e-6, "model does not reproduce the clip"
    out = dict(src); out["joint_pos"], out["joint_vel"] = q, qvel
    for k in BODY_KEYS:
        out[k] = src[k] + (new[k] - old[k])
    assert np.array_equal(q[:, :ROOT_QPOS], q0[:, :ROOT_QPOS]), "root moved"
    np.savez(a.out, **out); print(f"[pilotA] wrote {a.out}")


if __name__ == "__main__":
    main()
