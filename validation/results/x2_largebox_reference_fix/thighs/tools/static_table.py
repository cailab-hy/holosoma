"""Static picture of the hands-on-thighs clip: per hold frame, the upper-body joint torques without hands, with the
minimax contact forces and with the least-force contact forces (waist pitch <= 20 N m, every ratio <= 0.85), mu 0.5 and
mu 0 (normal force only); hand force split; share of the upper-body weight carried."""
import sys
import numpy as np
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import tlib
C = tlib.Ctx()
q = np.load(sys.argv[1])["joint_pos"].astype(float)
up = [C.names[i][:-6] for i in C.upper_idx]
W_UP = C.m.body_subtreemass[C.m.body("waist_pitch_link").id] * 9.81
lean = np.array([C.lean(x) for x in q])
holds = {"stoop1 hold": [t for t in range(0, 113) if lean[t] >= 48.0], "stoop2 hold": [t for t in range(198, 325) if lean[t] >= 48.0]}
for name, ts in holds.items():
    print(f"== {name}: frames {ts[0]}-{ts[-1]} ({len(ts)}), lean {lean[ts].min():.1f}-{lean[ts].max():.1f} deg")
    rows = {k: [] for k in ("r0", "r", "rm", "rm0", "Fm", "Fz", "wp0", "wpm")}
    for t in ts:
        cons = [(C.hand_body[s], *tlib.contact_from_geom(C, q[t], s)[:2]) for s in tlib.SIDES]
        r0, rr0, tu0, _ = C.support_lp(q[t], [])
        r, rr, tu, F = C.support_lp(q[t], cons)
        rm, rrm, tum, Fm = C.support_lp(q[t], cons, minforce=(0.85, 20.0))
        mu = tlib.MU
        tlib.MU = 0.0
        rm0 = C.support_lp(q[t], cons, minforce=(0.85, 20.0))[0]
        tlib.MU = mu
        rows["r0"].append(r0); rows["r"].append(r); rows["rm"].append(rm); rows["rm0"].append(rm0)
        rows["Fm"].append(sum(f @ c[2] for f, c in zip(Fm, cons))); rows["Fz"].append(sum(f[2] for f in Fm))
        rows["wp0"].append(-tu0[up.index("waist_pitch")]); rows["wpm"].append(-tum[up.index("waist_pitch")])
    a = {k: np.array(v) for k, v in rows.items()}
    print(f"  no hands: max ratio {a['r0'].min():.2f}-{a['r0'].max():.2f}, waist pitch {a['wp0'].min():.1f}-{a['wp0'].max():.1f} N m (envelope 23.9)")
    print(f"  minimax contact forces: max ratio {a['r'].min():.2f}-{a['r'].max():.2f}")
    print(f"  least force (wp <= 20, ratios <= 0.85): total normal force {a['Fm'].min():.0f}-{a['Fm'].max():.0f} N (mean {a['Fm'].mean():.0f}),"
          f" vertical {a['Fz'].mean():.0f} N = {100*a['Fz'].mean()/W_UP:.0f}% of the {W_UP:.0f} N above waist_pitch; feasible with mu = 0 in "
          f"{int(np.isfinite(a['rm0']).sum())}/{len(ts)} frames")
for t in (40, 265):
    cons = [(C.hand_body[s], *tlib.contact_from_geom(C, q[t], s)[:2]) for s in tlib.SIDES]
    lo, hi = C.envelope(q[t])
    _, rr0, tu0, _ = C.support_lp(q[t], [])
    _, rr, tu, F = C.support_lp(q[t], cons)
    _, rrm, tum, Fm = C.support_lp(q[t], cons, minforce=(0.85, 20.0))
    print(f"\n== frame {t} (lean {lean[t]:.1f}): joint | envelope [lo, hi] N m | no hands tau (ratio) | minimax tau (ratio) | least-force tau (ratio)")
    for j, n in enumerate(up):
        i = C.upper_idx[j]
        print(f"  {n:20s} [{lo[i]:6.1f},{hi[i]:5.1f}] | {tu0[j]:6.1f} ({rr0[j]:.2f}) | {tu[j]:6.1f} ({rr[j]:.2f}) | {tum[j]:6.1f} ({rrm[j]:.2f})")
    for s, f, fm, c in zip(tlib.SIDES, F, Fm, cons):
        print(f"  {s} hand force: minimax {np.round(f, 1)} N (normal {f @ c[2]:.1f}), least-force {np.round(fm, 1)} N (normal {fm @ c[2]:.1f}); "
              f"contact normal {np.round(c[2], 2)}")
