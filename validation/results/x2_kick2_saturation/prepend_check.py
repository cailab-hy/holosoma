"""Check the default-pose prepend/append of a WBT clip: standing height, joint distance and lerp consistency."""
import sys, re, ast
import numpy as np, mujoco

def default_angles(robot_py, var):
    t = open(robot_py).read(); i = t.index(f"{var} = RobotConfig("); seg = t[i:]
    j = seg.index("default_joint_angles={"); k = seg.index("}", j)
    return ast.literal_eval(seg[j + len("default_joint_angles="):k + 1])

def yaw_quat(q):  # wxyz -> yaw-only wxyz
    w, x, y, z = q; yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

def fk(model, data, qpos):
    data.qpos[:] = qpos; mujoco.mj_kinematics(model, data); return data.xpos.copy()

def main(xml, robot_var, init_z, motion, check_bodies):
    model = mujoco.MjModel.from_xml_path(xml); data = mujoco.MjData(model)
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)][1:]
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    m = np.load(motion); qs = m["joint_pos"]; mj = [str(n) for n in m["joint_names"]]
    assert mj == joints, "joint order"
    dflt = default_angles("src/holosoma/holosoma/config_values/robot.py", robot_var)
    qd = np.array([dflt[n] for n in joints])
    bidx = [bodies.index(b) for b in check_bodies]
    foot = [i for i, b in enumerate(bodies) if "ankle_roll" in b or "foot_contact" in b]
    for tag, f in (("prepend (default -> frame 0)", 0), ("append (last frame -> default)", -1)):
        clip = qs[f].copy()
        d = clip.copy(); d[:3] = [clip[0], clip[1], init_z]; d[3:7] = yaw_quat(clip[3:7]); d[7:] = qd
        pd, pc = fk(model, data, d), fk(model, data, clip)
        # standing height: lowest foot-related body z in each pose
        print(f"  {tag}: joint dist {np.linalg.norm(clip[7:] - qd):.2f} rad | root z default {init_z:.3f} vs clip {clip[2]:.3f}"
              f" | min foot-body z default {pd[foot, 2].min():.3f} vs clip {pc[foot, 2].min():.3f}")
        worst = 0.0
        for a in np.linspace(0, 1, 101):
            q = d.copy(); q[:3] = (1 - a) * d[:3] + a * clip[:3]; q[7:] = (1 - a) * d[7:] + a * clip[7:]
            # slerp root quat
            q0, q1 = d[3:7], clip[3:7]; dot = np.dot(q0, q1); q1 = q1 if dot >= 0 else -q1; dot = abs(dot)
            th = np.arccos(min(dot, 1.0)); q[3:7] = q0 if th < 1e-6 else (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
            lerped = (1 - a) * pd + a * pc
            err = np.linalg.norm(fk(model, data, q)[bidx] - lerped[bidx], axis=1).max()
            worst = max(worst, err)
        print(f"    max |FK(lerp q) - lerp(body pos)| over checked bodies: {worst:.3f} m (eval limit 0.25)")

robots = {
 "G1": ("src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml", "g1_29dof", 0.76,
        ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]),
 "X2": ("src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml", "x2_ultra_29dof", 0.66,
        ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_roll_link", "right_wrist_roll_link"]),
}
for robot, motion in [("G1", "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/fight1_subject3_frames_5000_5241_mj.npz"),
                      ("X2", "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/fight1_subject3_frames_5000_5241_mj.npz"),
                      ("G1", "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/dance1_subject3_frames_172_412_mj.npz"),
                      ("X2", "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/dance1_subject3_frames_172_412_mj.npz")]:
    xml, var, z, bodies = robots[robot]
    print(f"{robot} {motion.split('/')[-1]}")
    main(xml, var, z, motion, bodies)
