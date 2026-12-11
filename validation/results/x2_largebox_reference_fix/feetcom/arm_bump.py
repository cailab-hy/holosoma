"""Clear the left upper arm from the left knee in the feet/CoM-fixed original (stoop-2 hold).

Adds a C2 (quintic smoothstep) bump of +AMP deg on left_shoulder_roll_joint (abduction) over [A, B] with RAMP-frame
ramps, then rewrites joint_vel and the body arrays with the converter difference-add convention
(new = old + conv(new) - conv(old)); frames outside [A - RAMP - 2, B + RAMP + 2] stay bit-identical.
Then checks, on the training MJCF capsules: every non-adjacent collision pair distance (all frames), the upper-arm /
forearm vs legs pairs, the lowest arm geom above the floor, and the static waist-pitch load (not worse than before).
usage: python arm_bump.py IN.npz OUT.npz [AMP_DEG]
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_largebox_reference_fix")
import check_largebox_reference as H  # noqa: E402

A, B, RAMP = 245, 289, 10


def smooth(x):
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def main(inp, out, amp_deg):
    with np.load(inp) as f:
        c = {k: np.array(f[k]) for k in f.files}
    names = list(c["joint_names"])
    j = 7 + names.index("left_shoulder_roll_joint")
    T = len(c["joint_pos"])
    t = np.arange(T)
    w = np.minimum(smooth((t - (A - RAMP)) / RAMP), smooth(((B + RAMP) - t) / RAMP))
    q_old = c["joint_pos"].astype(np.float64)
    q_new = q_old.copy()
    q_new[:, j] += np.radians(amp_deg) * w
    dt = 1.0 / float(c["fps"][0])
    mc = mujoco.MjModel.from_xml_path(H.CONV_MJCF)
    lim = mc.jnt_range[mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_JOINT, "left_shoulder_roll_joint")]
    assert lim[0] <= q_new[:, j].min() and q_new[:, j].max() <= lim[1], (q_new[:, j].min(), q_new[:, j].max(), lim)
    v_old, v_new = H.converter_qvel(q_old, dt), H.converter_qvel(q_new, dt)
    s_old, s_new = H.fk_states(mc, q_old, v_old), H.fk_states(mc, q_new, v_new)
    touched = np.zeros(T, bool)
    touched[max(0, A - RAMP - 2):min(T, B + RAMP + 3)] = True
    n = dict(c)
    n["joint_pos"] = np.where(touched[:, None], q_new, c["joint_pos"]).astype(c["joint_pos"].dtype)
    jv = c["joint_vel"] + (v_new - v_old)
    n["joint_vel"] = np.where(touched[:, None], jv, c["joint_vel"]).astype(c["joint_vel"].dtype)
    for k in H.BODY_KEYS:
        nb = c[k] + (s_new[k] - s_old[k])
        n[k] = np.where(touched[:, None, None], nb, c[k]).astype(c[k].dtype)
    np.savez(out, **n)
    print(f"wrote {out}: +{amp_deg} deg left shoulder roll over f{A}-{B} (ramps {RAMP}); touched f{np.flatnonzero(touched)[0]}-{np.flatnonzero(touched)[-1]}")

    # checks on the training MJCF capsules
    m = H.train_model()
    d = mujoco.MjData(m)
    Bo = mujoco.mjtObj.mjOBJ_BODY
    bn = lambda g: mujoco.mj_id2name(m, Bo, m.geom_bodyid[g])
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    par = m.body_parentid
    pairs = [(a, b) for i, a in enumerate(col) for b in col[i + 1:]
             if m.geom_bodyid[a] != m.geom_bodyid[b] and par[m.geom_bodyid[a]] != m.geom_bodyid[b] and par[m.geom_bodyid[b]] != m.geom_bodyid[a]]
    arm = [g for g in col if any(k in bn(g) for k in ("elbow", "wrist", "hand"))]
    wpd = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")]
    res = {}
    for tag, q in (("before", q_old), ("after", n["joint_pos"].astype(np.float64))):
        worst, mind, hand, load = {}, np.full(T, np.inf), np.zeros(T), np.zeros(T)
        for tt in range(T):
            d.qpos[:] = q[tt]
            d.qvel[:] = 0
            d.qacc[:] = 0
            mujoco.mj_inverse(m, d)
            load[tt] = abs(d.qfrc_inverse[wpd])
            hand[tt] = min(H.lowest_z(m, d, g) for g in arm)
            for a, b in pairs:
                dist = mujoco.mj_geomDistance(m, d, a, b, 0.05, None)
                key = (bn(a), bn(b))
                if dist < worst.get(key, (np.inf, 0))[0]:
                    worst[key] = (dist, tt)
                mind[tt] = min(mind[tt], dist)
        res[tag] = (worst, hand, load)
        low = sorted(worst.items(), key=lambda kv: kv[1][0])[:6]
        print(f"[{tag}] closest non-adjacent pairs: " + "; ".join(f"{a}-{b} {v[0]*1000:.2f} mm @f{v[1]}" for (a, b), v in low))
        print(f"[{tag}] lowest arm geom min {hand.min()*100:.2f} cm; static waist load max {load.max():.2f} Nm")
    lb, la = res["before"][2], res["after"][2]
    print(f"waist load after - before: max {np.max(la - lb):+.3f} Nm (frames worse by > 0.05 Nm: {int(np.sum(la - lb > 0.05))})")
    g = lambda W: W.get(("left_shoulder_yaw_link", "left_knee_link"), W.get(("left_knee_link", "left_shoulder_yaw_link"), (np.nan, 0)))
    ub = g(res["before"][0])
    ua = g(res["after"][0])
    print(f"left upper arm - left knee: before {ub[0]*1000:.2f} mm @f{ub[1]}, after {ua[0]*1000:.2f} mm @f{ua[1]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)
