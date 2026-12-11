import sys
import mujoco
import numpy as np
D = sys.argv[1]; C = f"{D}/cache"
R = "/home/cai/holosoma/src/holosoma/holosoma/data/robots"
LEG = {"x2": 0.675, "g1": 0.689}
SEG = {"stand 100-104": (100, 105), "hold1": (30, 60), "rise1": (60, 105), "hold2": (255, 285), "rise2": (285, 325)}
def hz_rows(tag):
    z = np.load(f"{C}/raw_{tag}.npz"); n = len(np.load(f"{C}/mj_{tag}.npz")["lean"])
    Rt, pt, bp = z["Rt"][:n].astype(np.float64), z["pt"][:n].astype(np.float64), z["bp"][:n].astype(np.float64).reshape(n, 14, 3)
    zz = pt[:, 2:3] + np.einsum("nj,nkj->nk", Rt[:, 2], bp)
    return 0.5 * (zz[:, 1] + zz[:, 4]), z["frame"][:n], z["kstep"][:n], z["ref_q"], z["ref_root"]
def hz_ref(rb, rq, rr):
    spec = mujoco.MjSpec.from_file(f"{R}/{'x2/x2_ultra_29dof' if rb=='x2' else 'g1/g1_29dof'}.xml")
    g = spec.worldbody.add_geom(); g.name = "floor"; g.type = mujoco.mjtGeom.mjGEOM_PLANE; g.size = [6, 6, .1]
    m = spec.compile(); d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("left_hip_roll_link", "right_hip_roll_link")]
    out = []
    for f in range(len(rq)):
        d.qpos[:7], d.qpos[7:] = rr[f], rq[f]; mujoco.mj_kinematics(m, d); out.append(d.xpos[ids, 2].mean())
    # straight-leg standing hip height (all joints 0)
    d.qpos[:] = 0; d.qpos[3] = 1; mujoco.mj_kinematics(m, d)
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("left_ankle_roll_link",)]
    return np.array(out)
H, hf, hk, xq, xr = hz_rows("HP"); G, gf, gk, gq, gr = hz_rows("G1")
XR, GR = hz_ref("x2", xq, xr), hz_ref("g1", gq, gr)
print("hip-roll origin height / leg length (p50 settled late-40% rows; refs mean): HP | X2 ref | G1 teacher | G1 ref")
for s, (a, b) in SEG.items():
    mh = (hk >= 30) & (hf >= a) & (hf < b); mg = (gk >= 30) & (gf >= a) & (gf < b)
    print(f"   {s:14s} HP {np.median(H[mh])/LEG['x2']:.2f} | Xref {XR[a:b].mean()/LEG['x2']:.2f} | G1 {np.median(G[mg])/LEG['g1']:.2f} | G1ref {GR[a:b].mean()/LEG['g1']:.2f}"
          f"   (cm: HP {100*np.median(H[mh]):.0f}, Xref {100*XR[a:b].mean():.0f}, G1 {100*np.median(G[mg]):.0f}, G1ref {100*GR[a:b].mean():.0f})")
