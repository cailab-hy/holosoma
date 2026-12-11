"""Where are the CoM / ZMP relative to the feet: along the mean foot forward axis, distance behind the toe line and in
front of the heel line (1-cm support end points)."""
import numpy as np, sys, mujoco
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import tlib, check_thighs as CT
import build_largebox_reference as BL
C = tlib.Ctx()
frames = [int(x) for x in sys.argv[2].split(",")]
for path in (tlib.SRC, sys.argv[1]):
    q = np.load(path)["joint_pos"].astype(float)
    dyn = CT.dynamics(C, q, [[] for _ in range(C.T)])
    m, d = C.m, C.d
    print("==", path.split("/")[-2])
    for t in frames:
        d = C.kin(q[t])
        fx = np.mean([d.xmat[m.body(f"{s}_ankle_roll_link").id].reshape(3, 3)[:2, 0] for s in tlib.SIDES], 0)
        fx /= np.linalg.norm(fx)
        pts = []
        for g in C.sole:
            if tlib.E.lowest_z(m, d, g) < 0.01:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
                pts += [(d.geom_xpos[g] + ax)[:2], (d.geom_xpos[g] - ax)[:2]]
        pts = np.array(pts)
        proj = pts @ fx
        com = d.subtree_com[1][:2] @ fx
        print(f"  f{t}: CoM {(proj.max()-com)*100:5.1f} cm behind the toes / {(com-proj.min())*100:5.1f} in front of the heels; "
              f"ZMP margin {dyn['zmp_margin'][t]*100:5.1f}, lean {C.lean(q[t]):4.1f}")
# ZMP position along the foot axis for the candidate
q = np.load(sys.argv[1])["joint_pos"].astype(float)
md = mujoco.MjModel.from_xml_path(tlib.TRAIN_MJCF)
md.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
from scipy.signal import savgol_filter
T = C.T
inc = np.zeros((T - 1, md.nv))
for t in range(T - 1):
    mujoco.mj_differentiatePos(md, inc[t], 1.0, q[t], q[t + 1])
u = np.concatenate([np.zeros((1, md.nv)), np.cumsum(inc, 0)], 0)
qv = savgol_filter(u, 21, 3, deriv=1, delta=C.dt, axis=0, mode="interp")
qa = savgol_filter(u, 21, 3, deriv=2, delta=C.dt, axis=0, mode="interp")
dd = mujoco.MjData(md)
for t in frames:
    dd.qpos[:] = q[t]; dd.qvel[:] = qv[t]; dd.qacc[:] = qa[t]
    mujoco.mj_inverse(md, dd)
    z = BL.zmp_of(dd.qfrc_inverse[:6], dd.xmat[1].reshape(3, 3), dd.xpos[1])
    d = C.kin(q[t])
    fx = np.mean([d.xmat[C.m.body(f"{s}_ankle_roll_link").id].reshape(3, 3)[:2, 0] for s in tlib.SIDES], 0); fx /= np.linalg.norm(fx)
    fy = np.array([-fx[1], fx[0]])
    pts = []
    for g in C.sole:
        if tlib.E.lowest_z(C.m, d, g) < 0.01:
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * C.m.geom_size[g][1]
            pts += [(d.geom_xpos[g] + ax)[:2], (d.geom_xpos[g] - ax)[:2]]
    pts = np.array(pts)
    print(f"  f{t} ZMP {(pts@fx).max()-z@fx:+.3f} behind toes, {z@fx-(pts@fx).min():+.3f} ahead of heels, lateral {z@fy-(pts@fy).min():+.3f} / {(pts@fy).max()-z@fy:+.3f}")
