"""Static feasibility vs trunk lean at deep-hold frames: hands (hand capsule end-cap) on the outer-top of the thighs."""
import numpy as np, sys
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import tlib
import build_largebox_reference as BL
C = tlib.Ctx()
up = [C.names[i][:-6] for i in C.upper_idx]
S, A = float(sys.argv[1]) if len(sys.argv) > 1 else -0.14, np.radians(float(sys.argv[2]) if len(sys.argv) > 2 else 30)
frames = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [30, 45, 55, 260, 270, 280]
leans = [40, 45, 50, 55, 60, 65]
print(f"contact s={S} alpha={np.degrees(A):.0f}")
print("frame lean | no-hand max ratio (wp Nm) | minimax ratio [worst joints] | min-force (ratio<=0.85, wp<=20): Fn L/R N, worst ratio | elbow L/R deg | align L/R | gap mm | clear mm | CoM cm")
for t in frames:
    L0 = C.lean(C.q0[t])
    prev = {}
    for target in leans:
        q = C.trunk_pose(t, np.radians(L0 - target))
        infos = {}
        for side in tlib.SIDES:
            sg = 1 if side == "left" else -1
            xref = np.array([-0.4, sg * 0.35, 0, -1.0, 0, 0, 0])
            q, info = tlib.solve_arm(C, q, side, S, A, 0.002, xref, elbow_drop=0.05, w_ref=[0.05, 0.05, 0.05, 0.02, 0.1, 0.1, 0.1])
            infos[side] = info
        contacts = [(C.hand_body[sd], *tlib.contact_from_geom(C, q, sd)[:2]) for sd in tlib.SIDES]
        r0, rr0, tu0, _ = C.support_lp(q, [])
        r, rr, tu, F = C.support_lp(q, contacts)
        rm, rrm, tum, Fm = C.support_lp(q, contacts, minforce=(0.85, 20.0))
        fn = [f @ c[2] for f, c in zip(Fm, contacts)] if Fm is not None else [np.nan, np.nan]
        worst = np.argsort(-rr)[:3]
        wm = int(np.argmax(rrm)) if rrm is not None else 0
        meas = BL.measure(q, full=True)
        el = [np.degrees(q[C.qi[f"{s}_elbow_joint"]]) for s in tlib.SIDES]
        print(f"f{t:3d} {C.lean(q):4.1f} | {r0:.2f} ({tu0[1]:6.1f}) | {r:.2f} [{', '.join(f'{up[j]} {rr[j]:.2f}' for j in worst)}] | "
              f"{fn[0]:5.1f}/{fn[1]:5.1f} worst {up[wm] if rrm is not None else '-'} {rrm[wm] if rrm is not None else np.nan:.2f} wp {tum[1] if tum is not None else np.nan:6.1f} | "
              f"{el[0]:5.0f}/{el[1]:5.0f} | {infos['left']['align_deg']:3.0f}/{infos['right']['align_deg']:3.0f} | "
              f"{infos['left']['gap']*1000:4.1f}/{infos['right']['gap']*1000:4.1f} | {min(infos['left']['clear'], infos['right']['clear'])*1000:4.1f} | {meas['com_margin']*100:4.1f}")
