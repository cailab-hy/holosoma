"""Extra outcome checks: end-level pooled windows with tests, fine failure hazards in the stoop windows, log violation types."""
import re, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
TAGS = ['HP', 'GM', 'W48', 'G1']


def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def z2(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2); return (k1 / n1 - k2 / n2) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


D = {}
for t in TAGS:
    z = np.load(C + f'c1d_{t}.npz'); d = {k: z[k] for k in ['episode_id', 'motion_time_step', 'next_global_step', 'next_done_motion_ends', 'next_done_bad_tracking']}
    eid = d['episode_id']; N = len(eid); b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; la = en - 1
    D[t] = dict(d=d, st=st, la=la, L=en - st, sgs=d['next_global_step'][st], s0=d['motion_time_step'][st] == 0, me=d['next_done_motion_ends'][la].astype(bool),
                smts=d['motion_time_step'][st].astype(np.int64))
print('== pooled windows of start gs: start-0 P(full) k/n % [CI] | all-episode me% | me% for starts before rise2')
W = {'B 6000-9399': (6000, 9399), 'end 8000-9399': (8000, 9399), 'end 8500-9399': (8500, 9399), 'end 9000-9399': (9000, 9399)}
pf = {}
for w, (lo, hi) in W.items():
    for t in TAGS:
        E = D[t]; m = (E['sgs'] >= lo) & (E['sgs'] <= hi); k = int((m & E['s0'] & E['me']).sum()); n = int((m & E['s0']).sum()); pf[(w, t)] = (k, n)
        pre = m & (E['smts'] < 385)
        ci = wil(k, n)
        print(f'  {w:14s} {t:4s} {k:4d}/{n:<5d} {100*k/n:5.1f}% [{ci[0]:4.1f},{ci[1]:4.1f}] | me {100*E["me"][m].mean():5.1f}% (n {int(m.sum())}) | me pre-rise2 {100*E["me"][pre].mean():5.1f}% (n {int(pre.sum())})')
    for a, b in [('HP', 'GM'), ('HP', 'W48'), ('HP', 'G1')]:
        k1, n1 = pf[(w, a)]; k2, n2 = pf[(w, b)]
        print(f'     {a} - {b}: {100*(k1/n1 - k2/n2):+5.1f} pp, z {z2(k1, n1, k2, n2):+.2f}')
print('\n== fine hazards (per 100 rows, bad-tracking) by 10-frame clip bins, rows gs in [8000,9399]; and [6000,9399]')
bins = list(range(-10, 330, 10))
for lo, hi in [(8000, 9399), (6000, 9399)]:
    print(f'-- rows gs [{lo},{hi}]; bins start at clip ' + ' '.join(f'{x:5d}' for x in bins[:-1]))
    for t in TAGS:
        d = D[t]['d']; gs = d['next_global_step']; clip = d['motion_time_step'].astype(np.int64) - 100; bt = d['next_done_bad_tracking'].astype(bool)
        m = (gs >= lo) & (gs <= hi)
        n = np.histogram(clip[m], bins)[0]; k = np.histogram(clip[m & bt], bins)[0]
        print(f'   {t:4s} ' + ' '.join(f'{100*a/max(b,1):5.2f}' for a, b in zip(k, n)))
# log: violation types (strict) per block, HP vs GM vs W48
R = '/home/cai/holosoma/validation/logs/x2_collect/'
L = {'HP': 'pilot_g1matched_handw3.20261209_162507.log', 'GM': 'pilot_g1matched.20261209_094236.log', 'W48': 'pilot_waist48.20261209_012823.log'}
K = ['strict_ref_pos_violation', 'strict_ref_ori_violation', 'strict_body_pos_violation', 'strict_ankle_pos_violation', 'strict_wrist_pos_violation',
     'Done reason bad_tracking', 'Done reason episodes', 'error_body_pos_wrist_max', 'error_body_pos_ankle_max', 'error_ref_rot']
ansi = re.compile(r'\x1b\[[0-9;]*m')
print('\n== training log (4096 envs), iterations 8100-10000 mean: strict violation shares (per env-step) ref_pos ref_ori body_pos ankle wrist | bad-tracking dones per log point | wrist/ankle max err | ref rot err')
for t, p in L.items():
    txt = ansi.sub('', open(R + p, errors='ignore').read()); parts = re.split(r'Learning iteration (\d+)/10000', txt)
    rows = []
    for i in range(1, len(parts), 2):
        if int(parts[i]) <= 8000: continue
        bl = parts[i + 1]; v = []
        for k in K:
            m = re.search(re.escape(k) + r':\s*(-?[0-9.eE+-]+)', bl); v.append(float(m.group(1)) if m else np.nan)
        rows.append(v)
    a = np.nanmean(np.array(rows), 0)
    print(f'   {t:4s} ' + ' '.join(f'{x:.5f}' for x in a[:5]) + f' | bt dones {a[5]*a[6]:.0f}/{a[6]:.0f} | wrist {a[7]:.4f} ankle {a[8]:.4f} | rot {a[9]:.4f}')
