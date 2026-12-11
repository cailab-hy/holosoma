import json, numpy as np
r = json.load(open('outcomes.json'))
def z2(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; p = (k1 + k2) / (n1 + n2); return (p1 - p2) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
for w in ['A', 'B']:
    t = r['THX'][w]
    for o in ['CAP', 'W48', 'G1']:
        u = r[o][w]
        zf = z2(t['full'], t['s0'], u['full'], u['s0'])
        zm = z2(t['me_pct'] / 100 * t['eps'], t['eps'], u['me_pct'] / 100 * u['eps'], u['eps'])
        zp = z2(t['me_pre'] / 100 * t['pre_n'], t['pre_n'], u['me_pre'] / 100 * u['pre_n'], u['pre_n'])
        print(f"{w} THX vs {o}: full {t['full_pct']:.1f} vs {u['full_pct']:.1f} z {zf:+.2f} | me {t['me_pct']:.1f} vs {u['me_pct']:.1f} z {zm:+.2f} | preR2 {t['me_pre']:.1f} vs {u['me_pre']:.1f} z {zp:+.2f}")
    for o in ['CAP']:
        s = ' '.join(f"{k}: {r['THX'][w+'_seg'][k]['haz']:.2f}/{r[o][w+'_seg'][k]['haz']:.2f} z {z2(r['THX'][w+'_seg'][k]['k'], r['THX'][w+'_seg'][k]['n'], r[o][w+'_seg'][k]['k'], r[o][w+'_seg'][k]['n']):+.1f}" for k in r['THX'][w+'_seg'])
        print(f'   hazards THX/CAP {s}')
