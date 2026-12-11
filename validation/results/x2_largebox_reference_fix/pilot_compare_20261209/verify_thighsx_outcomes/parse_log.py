"""Training-log done-reason trend (every 100 iterations) vs the dataset's motion-end share by end step."""
import re, json, numpy as np
LOG = '/home/cai/holosoma/validation/logs/x2_collect/'
F = {'THX': 'pilot_thighsx.20261209_031354.log', 'CAP': 'pilot_cap22fc.20261208_211749.log', 'W48': 'pilot_waist48.20261209_012823.log'}
res = json.load(open('/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/outcomes.json'))
for tag, fn in F.items():
    txt = open(LOG + fn, errors='ignore').read()
    it = [int(x) for x in re.findall(r'Learning iteration (\d+)/10000', txt)]
    me = [float(x) for x in re.findall(r'Done reason motion_ends: ([0-9.]+)', txt)]
    ln = [float(x) for x in re.findall(r'Mean episode length: ([0-9.]+)', txt)]
    n = min(len(it), len(me))
    it, me = np.array(it[:n]), np.array(me[:n])
    def w(lo, hi): m = (it > lo) & (it <= hi); return me[m].mean() * 100
    data = np.array(res[tag]['me_by_end100']) * 100
    def dw(lo, hi): return np.nanmean(data[lo // 100:hi // 100])
    print(f'{tag}: log entries {n} (lengths parsed {len(ln)}) | log motion_ends share mean over iters (6000,7000] {w(6000,7000):.1f} (7000,8000] {w(7000,8000):.1f} (8000,9000] {w(8000,9000):.1f} (9000,10000] {w(9000,10000):.1f}'
          f' | dataset motion-end share by end step, same bins {dw(6000,7000):.1f} {dw(7000,8000):.1f} {dw(8000,9000):.1f} {dw(9000,10000):.1f}')
    print('   last 15 log values:', ' '.join(f'{x*100:.0f}' for x in me[-15:]))
    if ln: print('   mean episode length last 10:', ' '.join(f'{x:.0f}' for x in ln[-10:]))
    x = it[it > 6000] / 1000.; y = me[it > 6000] * 100; b = np.polyfit(x, y, 1)
    x2 = it[it > 8000] / 1000.; y2 = me[it > 8000] * 100; b2 = np.polyfit(x2, y2, 1)
    print(f'   log slope (pp per 1k iters): from 6000 {b[0]:+.2f}, from 8000 {b2[0]:+.2f}')
