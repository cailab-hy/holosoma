"""Own parse of the training logs (all 4096 envs, logged every 100 iterations): done-reason shares, episode length."""
import re, numpy as np
R = '/home/cai/holosoma/validation/logs/x2_collect/'
L = {'GM': 'pilot_g1matched.20261209_094236.log', 'W48': 'pilot_waist48.20261209_012823.log', 'CAP': 'pilot_cap22fc.20261208_211749.log',
     'THX': 'pilot_thighsx.20261209_031354.log', 'BASE': 'collect_largebox_rerun.20261208_070338.log'}
ansi = re.compile(r'\x1b\[[0-9;]*m')
K = {'len': 'Mean episode length', 'avg': 'Env/average_episode_length', 'me': 'Done reason motion_ends', 'bt': 'Done reason bad_tracking',
     'to': 'Done reason timeout', 'rew': 'Mean reward', 'n': 'Done reason episodes'}
res = {}
for tag, p in L.items():
    txt = ansi.sub('', open(R + p, errors='ignore').read())
    parts = re.split(r'Learning iteration (\d+)/10000', txt)
    rows = []
    for i in range(1, len(parts), 2):
        b = parts[i + 1]; v = [int(parts[i])]
        for k in K.values():
            m = re.search(re.escape(k) + r':\s*(-?[0-9.]+)', b); v.append(float(m.group(1)) if m else np.nan)
        rows.append(v)
    res[tag] = np.array(rows)
print('block means per 1000 iterations: done=motion_end % | mean ep len (steps) | env avg ep len | mean reward')
for tag, a in res.items():
    print(f'-- {tag}: {len(a)} points, last iteration {int(a[-1, 0])}')
    for k in range(10):
        m = (a[:, 0] > 1000 * k) & (a[:, 0] <= 1000 * (k + 1))
        print(f'   {1000*k+100:5d}-{1000*(k+1):5d}: me {100*np.nanmean(a[m, 3]):5.1f}%  len {np.nanmean(a[m, 1]):6.1f}  avg {np.nanmean(a[m, 2]):6.1f}  rew {np.nanmean(a[m, 6]):7.2f}')
    for lo in (6000, 8000):
        m = a[:, 0] >= lo; b = np.polyfit(a[m, 0] / 1000, 100 * a[m, 3], 1)
        print(f'   it>={lo}: slope of done=motion_end {b[0]:+.2f} pp/1k (fit at 10000: {b[0]*10+b[1]:.1f}%)')
    print('   last 5: ' + ', '.join(f'{int(i)}:{100*v:.1f}%' for i, v in zip(a[-5:, 0], a[-5:, 3])))
