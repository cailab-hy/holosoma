import numpy as np
C = 'cache/'
out = {}
for tag in ['THX', 'CAP', 'W48']:
    s = dict(np.load(C + f'scal_{tag}.npz')); gs = s['next_global_step']; clip = s['motion_time_step'] - 100
    bt = s['next_done_bad_tracking'].astype(bool); w = (gs >= 6000) & (gs <= 9399)
    edges = list(range(-100, 0, 50)) + list(range(0, 330, 15)) + [325, 424]
    edges = sorted(set(edges))
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = w & (clip >= a) & (clip < b); row.append((a, b, 100 * bt[m].sum() / max(m.sum(), 1), bt[m].sum()))
    out[tag] = row
print('clip bin   ' + '  '.join(f'{t:>12s}' for t in out))
for i in range(len(out['THX'])):
    a, b = out['THX'][i][:2]
    print(f'[{a:4d},{b:4d}) ' + '  '.join(f'{out[t][i][2]:6.2f} ({out[t][i][3]:3d})' for t in out))
