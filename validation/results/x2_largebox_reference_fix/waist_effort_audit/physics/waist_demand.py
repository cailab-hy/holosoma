"""Waist-pitch torque a perfect tracker needs along each X2 training clip (inverse dynamics of the reference),
compared with what the training PD can deliver under the FastSAC target bound, for E = 24 and E = 48.

ID: mj_inverse on the free-floating model, contacts and frictionloss disabled (the arms are assumed not to touch
anything; the waist torque depends only on the motion of the subtree above it). qvel/qacc from finite differences
of qpos (mj_differentiatePos), Savitzky-Golay smoothed (window 11 @ 50 Hz, order 3).
PD envelope (kp 40, kd 5, target in [-0.314, 0.314]):
  backward (tau < 0): |tau| <= min(E, 40 (q + 0.314) + 5 qd)
  forward  (tau > 0): |tau| <= min(E, 40 (0.314 - q) - 5 qd)
plus the 0.33 Nm Coulomb friction, which the motor must overcome when the joint moves (ignored at rest).
"""

import sys

import mujoco
import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from x2sim import CAP24, NAMES, REPO, WP, XML

CLIPS = {
    "largebox orig": f"{REPO}/src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz",
    "largebox cap24": CAP24,
    "kick2 (fight1 5000-5241)": f"{REPO}/src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/fight1_subject3_frames_5000_5241_mj.npz",
    "dance1": f"{REPO}/src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/dance1_subject3_frames_172_412_mj.npz",
}

spec = mujoco.MjSpec.from_file(XML)
for k in list(spec.keys):
    spec.delete(k)
spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS | mujoco.mjtDisableBit.mjDSBL_LIMIT
m = spec.compile()
d = mujoco.MjData(m)
qadr = np.array([m.joint(n).qposadr[0] for n in NAMES])
vadr = np.array([m.joint(n).dofadr[0] for n in NAMES])
kp, kd, lo, hi = 40.0, 5.0, -0.314, 0.314

for name, path in CLIPS.items():
    z = np.load(path)
    jp = z["joint_pos"].astype(np.float64)
    fps = int(z["fps"][0])
    dt = 1.0 / fps
    T = len(jp)
    Q = np.zeros((T, m.nq))
    Q[:, :7] = jp[:, :7]
    Q[:, qadr] = jp[:, 7:]
    V = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(0, t - 1), min(T - 1, t + 1)
        mujoco.mj_differentiatePos(m, V[t], (b - a) * dt, Q[a], Q[b])
    V = savgol_filter(V, 11, 3, axis=0, mode="interp")
    A = savgol_filter(V, 11, 3, deriv=1, delta=dt, axis=0, mode="interp")
    tau = np.zeros(T)
    for t in range(T):
        d.qpos[:] = Q[t]
        d.qvel[:] = V[t]
        d.qacc[:] = A[t]
        mujoco.mj_inverse(m, d)
        tau[t] = d.qfrc_inverse[vadr[WP]]
    q = jp[:, 7 + WP]
    qd = V[:, vadr[WP]]
    back = tau < 0
    pd_raw = np.where(back, kp * (q - lo) + kd * qd, kp * (hi - q) - kd * qd)
    need = np.abs(tau) + np.where(np.abs(qd) > 0.05, 0.33, 0.0)
    env24 = np.minimum(24.0, pd_raw)
    env48 = np.minimum(48.0, pd_raw)
    over24 = need > env24 + 1e-9
    over48 = need > env48 + 1e-9
    only48 = over24 & ~over48
    print(f"== {name}: {T} frames, waist pitch in [{q.min():.3f}, {q.max():.3f}], |qd| max {np.abs(qd).max():.2f} rad/s")
    print(f"   ID waist-pitch torque: max |tau| {np.abs(tau).max():.1f} Nm, p95 {np.percentile(np.abs(tau), 95):.1f}, frames |tau|>24: {(np.abs(tau) > 24).sum()}")
    print(f"   frames over the E=24 PD envelope: {over24.sum()} | over the E=48 envelope: {over48.sum()} | fixed by E=48 alone: {only48.sum()}")
    print(f"   frames on/above the soft limit 0.2826: {(q > 0.2826).sum()}; PD raw capacity (E unlimited) max {pd_raw.max():.1f} Nm, frames where it exceeds 24: {(pd_raw > 24).sum()}")
    if only48.any():
        idx = np.where(only48)[0]
        print(f"   frames fixed by E=48: {idx[:30].tolist()}{' ...' if len(idx) > 30 else ''}; need there {need[idx].min():.1f}-{need[idx].max():.1f} Nm, qd {qd[idx].min():.2f}..{qd[idx].max():.2f}")
