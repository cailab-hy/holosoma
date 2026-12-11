import numpy as np, sys, mujoco, xml.etree.ElementTree as ET
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import tlib
C = tlib.Ctx()
q = np.load(sys.argv[1])["joint_pos"].astype(float)
vlim = {j.get("name"): float(j.find("limit").get("velocity")) for j in ET.parse(str(tlib.REPO / "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.urdf")).getroot().iter("joint") if j.find("limit") is not None and j.find("limit").get("velocity")}
vl = np.array([vlim[n] for n in C.names])
sh = np.abs(np.diff(q[:, 7:], axis=0)) / C.dt / vl
sh0 = np.abs(np.diff(C.q0[:, 7:], axis=0)) / C.dt / vl
print("speed share > 0.9 (frame, joint, share):")
for t, j in zip(*np.nonzero(sh > 0.9)):
    print(f"  {t}->{t+1} {C.names[j]} {sh[t, j]:.2f} (src {sh0[t, j]:.2f})")
acc = np.abs(np.diff(q[:, 7:], 2, axis=0)) / C.dt**2
acc0 = np.abs(np.diff(C.q0[:, 7:], 2, axis=0)) / C.dt**2
print("joint acc above the source's max per joint:")
for j in range(29):
    if acc[:, j].max() > acc0[:, j].max() * 1.0 + 1e-9:
        print(f"  {C.names[j]:28s} max {acc[:, j].max():7.0f} at f{acc[:, j].argmax()+1} (src max {acc0[:, j].max():7.0f})")
pairs = {s: tlib.clearance_pairs(C, s)[0] for s in tlib.SIDES}
m = C.m
print("other-arm-pair clearance < 3 mm:")
for t in range(C.T):
    d = C.kin(q[t])
    for s in tlib.SIDES:
        for g1, g2 in pairs[s]:
            dd = mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None)
            if dd < 0.003:
                print(f"  f{t} {m.geom(g1).name} - {m.geom(g2).name}: {dd*1000:.1f} mm")
