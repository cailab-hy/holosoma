import re, sys, numpy as np
L = {'W48': 'validation/logs/x2_collect/pilot_waist48.20261209_012823.log', 'CAP': 'validation/logs/x2_collect/pilot_cap22fc.20261208_211749.log',
     'BASE': 'validation/logs/x2_collect/collect_largebox_rerun.20261208_070338.log'}
ansi = re.compile(r'\x1b\[[0-9;]*m')
out = {}
for tag, p in L.items():
    txt = ansi.sub('', open('/home/cai/holosoma/' + p, errors='ignore').read())
    blocks = re.split(r'Learning iteration (\d+)/10000', txt)
    rows = []
    for i in range(1, len(blocks), 2):
        it = int(blocks[i]); b = blocks[i + 1]
        def g(k):
            m = re.search(re.escape(k) + r':\s*(-?[0-9.]+)', b); return float(m.group(1)) if m else np.nan
        rows.append((it, g('Mean episode length'), g('Env/average_episode_length'), g('Done reason motion_ends'), g('Done reason episodes'), g('Mean reward'), g('Done reason timeout')))
    out[tag] = np.array(rows)
for tag, a in out.items():
    print(f'-- {tag}: {len(a)} log points')
    # average per 1000-iteration block
    for k in range(10):
        m = (a[:, 0] > 1000 * k) & (a[:, 0] <= 1000 * (k + 1))
        print(f'   it {1000*k+100:5d}-{1000*(k+1):5d}: mean ep len {np.nanmean(a[m,1]):6.1f}  avg_ep_len {np.nanmean(a[m,2]):6.1f}  done=motion_end {100*np.nanmean(a[m,3]):5.1f}%  timeout {100*np.nanmean(a[m,6]):.2f}%  mean reward {np.nanmean(a[m,5]):6.2f}')
    m = a[:, 0] >= 8000
    x = a[m, 0] / 1000; y = 100 * a[m, 3]
    b = np.polyfit(x, y, 1); print(f'   it>=8000 linear fit of done=motion_end%: slope {b[0]:+.2f} pp/1k; last 5 points: ' + ', '.join(f'{int(i)}:{100*v:.1f}' for i, v in zip(a[-5:, 0], a[-5:, 3])))
