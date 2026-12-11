"""Own parse of the training logs (4096 training envs, logged every 100 iterations)."""
import re, numpy as np
R = '/home/cai/holosoma/validation/logs/x2_collect/'
L = {'HP': 'pilot_g1matched_handw3.20261209_162507.log', 'GM': 'pilot_g1matched.20261209_094236.log', 'W48': 'pilot_waist48.20261209_012823.log'}
ansi = re.compile(r'\x1b\[[0-9;]*m')
K = {'len': 'Mean episode length', 'avg': 'Env/average_episode_length', 'n': 'Done reason episodes', 'bt': 'Done reason bad_tracking',
     'me': 'Done reason motion_ends', 'to': 'Done reason timeout', 'rew': 'Mean reward', 'uc': 'Mean raw episode raw_rew_undesired_contacts',
     'ucw': 'Mean episode rew_undesired_contacts', 'lim': 'Mean raw episode raw_rew_limits_dof_pos'}
out = {}
for tag, p in L.items():
    txt = ansi.sub('', open(R + p, errors='ignore').read())
    parts = re.split(r'Learning iteration (\d+)/10000', txt)
    rows = []
    for i in range(1, len(parts), 2):
        b = parts[i + 1]; v = [int(parts[i])]
        for k in K.values():
            m = re.search(re.escape(k) + r':\s*(-?[0-9.eE+-]+)', b); v.append(float(m.group(1)) if m else np.nan)
        rows.append(v)
    a = np.array(rows); out[tag] = a
    col = {k: j + 1 for j, k in enumerate(K)}
    print(f'-- {tag}: {len(a)} log points, last iteration {int(a[-1, 0])}; block means: done=motion_end % (episode-weighted) | mean ep len | env avg ep len | mean reward | raw undesired-contact per episode | weighted')
    for k in range(10):
        m = (a[:, 0] > 1000 * k) & (a[:, 0] <= 1000 * (k + 1))
        w = a[m, col['n']]; me = np.nansum(a[m, col['me']] * w) / np.nansum(w)
        print(f'   {1000*k+100:5d}-{1000*(k+1):5d}: me {100*me:5.1f}%  len {np.nanmean(a[m, col["len"]]):6.1f}  avg {np.nanmean(a[m, col["avg"]]):6.1f}  rew {np.nanmean(a[m, col["rew"]]):6.2f}'
              f'  uc {np.nanmean(a[m, col["uc"]]):.3f}  ucw {np.nanmean(a[m, col["ucw"]]):+.4f}')
    for lo in (6000, 8000, 9000):
        m = a[:, 0] >= lo; b = np.polyfit(a[m, 0] / 1000, 100 * a[m, col['me']], 1)
        print(f'   it>={lo}: done=motion_end slope {b[0]:+.2f} pp/1k (fit at 10000: {b[0]*10+b[1]:.1f}%), n {int(m.sum())}')
    print('   last 6: ' + ', '.join(f'{int(i)}:{100*v:.1f}%/len {l:.0f}' for i, v, l in zip(a[-6:, 0], a[-6:, col['me']], a[-6:, col['len']])))
