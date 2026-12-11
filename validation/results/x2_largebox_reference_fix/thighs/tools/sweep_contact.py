"""Contact placement sweep at the deep-hold frames: elbow fold, alignment, minimax and min-force ratios."""
import numpy as np, sys
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import tlib
C = tlib.Ctx()
up = [C.names[i][:-6] for i in C.upper_idx]
frames = [40, 55, 270, 280]
cfgs = [(-0.14, 30, 0), (-0.14, 45, 0), (-0.14, 60, 0), (-0.12, 45, 0), (-0.16, 30, 20), (-0.16, 45, 20), (-0.16, 45, 35), (-0.16, 60, 30)]
for target in (45, 50, 55):
    print(f"== lean {target}")
    for s, a, b in cfgs:
        row = []
        for t in frames:
            L0 = C.lean(C.q0[t])
            q = C.trunk_pose(t, np.radians(L0 - target))
            infos = {}
            for side in tlib.SIDES:
                sg = 1 if side == "left" else -1
                xref = np.array([-0.4, sg * 0.35, 0, -1.0, 0, 0, 0])
                q, info = tlib.solve_arm(C, q, side, s, np.radians(a), 0.002, xref, beta=np.radians(b), elbow_drop=0.05,
                                         w_ref=[0.05, 0.05, 0.05, 0.02, 0.1, 0.1, 0.1], bounds_band=0.86)
                infos[side] = info
            contacts = [(C.hand_body[sd], *tlib.contact_from_geom(C, q, sd)[:2]) for sd in tlib.SIDES]
            r = C.support_lp(q, contacts)[0]
            rm, rrm, tum, Fm = C.support_lp(q, contacts, minforce=(0.85, 20.0))
            fn = sum(f @ c[2] for f, c in zip(Fm, contacts)) if Fm is not None else np.nan
            el = min(np.degrees(q[C.qi[f"{sd}_elbow_joint"]]) for sd in tlib.SIDES)
            al = max(infos[sd]["align_deg"] for sd in tlib.SIDES)
            err = max(infos[sd]["pos_err"] for sd in tlib.SIDES) * 1000
            row.append(f"f{t} r{r:.2f} F{fn:4.0f} el{el:4.0f} al{al:3.0f} e{err:3.0f}")
        print(f"  s{s:.2f} a{a:2d} b{b:2d} | " + " | ".join(row))
