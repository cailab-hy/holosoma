"""Own outcome metrics, HP vs GM / W48 / G1.
Episode = contiguous run of episode_id. start-0: first-row motion_time_step == 0. full run = start-0 & last row next_done_motion_ends.
Windows:  A = pilot_compare's 'late 40%': episodes whose first-row next_global_step >= 0.6-quantile of row gs; rows by row gs.
          B = censoring-safe: first-row gs in [6000, 9399] (max episode length 601 -> every such episode can finish by gs 10000);
              rows gs in [6000, 9399].
Hazard per segment = 100 * bad-tracking terminations / rows whose clip frame (mts - 100) lies in the segment."""
import json, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
OFF = 100
SEG = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
ALL = {'pre': (-100, 0), **SEG, 'post': (325, 424)}
LO, HI = 6000, 9399
TAGS = ['HP', 'GM', 'W48', 'G1']


def wilson(k, n, z=1.96):
    if n == 0: return [np.nan, np.nan]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def load(tag):
    z = np.load(C + f'c1d_{tag}.npz'); d = {k: z[k] for k in z.files}
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; la = en - 1
    E = dict(st=st, la=la, L=en - st, smts=d['motion_time_step'][st].astype(np.int64), lmts=d['motion_time_step'][la].astype(np.int64),
             sgs=d['next_global_step'][st].astype(np.int64), me=d['next_done_motion_ends'][la].astype(bool),
             bt=d['next_done_bad_tracking'][la].astype(bool), to=d['next_done_timeout'][la].astype(bool), ret=d['episode_return'][st].astype(np.float64))
    E['s0'] = E['smts'] == 0
    E['rowep'] = np.repeat(np.arange(len(st)), E['L'])
    E['epstep'] = np.arange(N) - np.repeat(st, E['L'])
    return d, E


def outc(E, m):
    s0 = m & E['s0']; full = s0 & E['me']; fullc = full & ~E['bt']; pre = m & (E['smts'] < 285 + OFF)
    return dict(eps=int(m.sum()), s0=int(s0.sum()), full=int(full.sum()), full_pct=100 * full.sum() / max(s0.sum(), 1),
                full_ci=wilson(full.sum(), s0.sum()), full_clean=int(fullc.sum()),
                me=100 * E['me'][m].mean(), me_ci=wilson(E['me'][m].sum(), m.sum()),
                pre_n=int(pre.sum()), me_pre=100 * E['me'][pre].mean(), me_pre_ci=wilson(E['me'][pre].sum(), pre.sum()),
                to=int((m & E['to']).sum()), L=float(E['L'][m].mean()), L_s0=float(E['L'][s0].mean()) if s0.any() else np.nan,
                ret=float(E['ret'][m].mean()), rows=int(E['L'][m].sum()))


def haz(d, rows, segs=ALL):
    clip = d['motion_time_step'].astype(np.int64) - OFF; bt = d['next_done_bad_tracking'].astype(bool); r = d['rewards']
    o = {}
    for s, (a, b) in segs.items():
        m = rows & (clip >= a) & (clip < b); n = int(m.sum()); k = int(bt[m].sum())
        o[s] = dict(n=n, k=k, h=100 * k / max(n, 1), ci=wilson(k, n), rew=float(r[m].mean()) if n else np.nan)
    return o


def ols(x, y):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    Xi = np.linalg.inv(X.T @ X); V = Xi @ (X.T * e ** 2) @ X @ Xi
    return b, np.sqrt(np.diag(V))


def ztest(a1, a2):
    p = (a1.sum() + a2.sum()) / (len(a1) + len(a2))
    return float((a2.mean() - a1.mean()) / np.sqrt(p * (1 - p) * (1 / len(a1) + 1 / len(a2))))


res = {}
for tag in TAGS:
    d, E = load(tag); gs = d['next_global_step'].astype(np.int64)
    q60 = float(np.quantile(gs, 0.6))
    mA = E['sgs'] >= q60; mB = (E['sgs'] >= LO) & (E['sgs'] <= HI)
    rA = gs >= q60; rB = (gs >= LO) & (gs <= HI)
    s0row = E['s0'][E['rowep']]
    r = dict(q60=q60, A=outc(E, mA), B=outc(E, mB), WHOLE=outc(E, np.ones(len(E['st']), bool)),
             hA=haz(d, rA), hB=haz(d, rB), hB0=haz(d, rB & s0row), hBset=haz(d, rB & (E['epstep'] >= 15)))
    # constant-hazard product over the clip for start-0 episodes (B) vs observed P(full)
    p = 1.0
    for s, (a, b) in ALL.items(): p *= (1 - r['hB0'][s]['h'] / 100) ** (b - a)
    r['implied_full'] = 100 * p
    # failure locations (clip frame of the bad-tracking last row), B
    lc = E['lmts'] - OFF
    for key, msk in [('fail_s0', mB & E['s0'] & E['bt']), ('fail_all', mB & E['bt'])]:
        tot = max(int(msk.sum()), 1)
        r[key] = {s: [int((msk & (lc >= a) & (lc < b)).sum()), 100 * (msk & (lc >= a) & (lc < b)).sum() / tot] for s, (a, b) in ALL.items()}
    # where start-0 episodes in B end: survival curve to each segment end
    s0B = mB & E['s0']
    r['surv_s0'] = {s: 100 * float(((E['lmts'][s0B] - OFF >= b) | E['me'][s0B]).mean()) for s, (a, b) in SEG.items()}
    # fine failure histogram (15-frame bins) for all B bad-tracking ends
    r['fail_hist15'] = np.histogram(lc[mB & E['bt']], np.arange(-100, 436, 15))[0].tolist()
    # number of rows at mts 0 for start-0 episodes (start hold)
    nz = np.add.reduceat((d['motion_time_step'] == 0).astype(np.int64), E['st'])
    r['hold0'] = [float(np.median(nz[s0B])), float(np.percentile(nz[s0B], 95))]
    # deciles (1000-step blocks of start gs; last block capped at 9399) and 500-step bins
    r['dec'] = []
    for k in range(10):
        lo, hi = 1000 * k, min(1000 * k + 999, HI)
        m = (E['sgs'] >= lo) & (E['sgs'] <= hi); rw = (gs >= lo) & (gs <= hi)
        x = outc(E, m); h = haz(d, rw, SEG); x['haz'] = [h[s]['h'] for s in SEG]; x['rew'] = float(d['rewards'][rw].mean()); r['dec'].append(x)
    r['bins'] = []
    for lo in range(4000, 9400, 500):
        hi = min(lo + 499, HI); m = (E['sgs'] >= lo) & (E['sgs'] <= hi); x = outc(E, m); x['lo'] = lo
        rw = (gs >= lo) & (gs <= hi); h = haz(d, rw, SEG); x['haz'] = [h[s]['h'] for s in SEG]; r['bins'].append(x)
    sl = {}
    for lo in (6000, 7000, 8000):
        m0 = E['s0'] & (E['sgs'] >= lo) & (E['sgs'] <= HI); m = (E['sgs'] >= lo) & (E['sgs'] <= HI)
        bf, sf = ols(E['sgs'][m0] / 1000., 100. * E['me'][m0]); bm, sm = ols(E['sgs'][m] / 1000., 100. * E['me'][m])
        bl, sL = ols(E['sgs'][m] / 1000., E['L'][m].astype(float))
        sl[lo] = dict(n0=int(m0.sum()), full=[bf[1], sf[1], bf[0] + 9.4 * bf[1]], me=[bm[1], sm[1], bm[0] + 9.4 * bm[1]], L=[bl[1], sL[1]])
    r['slopes'] = sl
    h1 = (E['sgs'] >= 6000) & (E['sgs'] <= 7699); h2 = (E['sgs'] >= 7700) & (E['sgs'] <= HI)
    r['halves'] = dict(full1=100 * E['me'][h1 & E['s0']].mean(), n1=int((h1 & E['s0']).sum()), full2=100 * E['me'][h2 & E['s0']].mean(), n2=int((h2 & E['s0']).sum()),
                       zf=ztest(E['me'][h1 & E['s0']], E['me'][h2 & E['s0']]), me1=100 * E['me'][h1].mean(), me2=100 * E['me'][h2].mean(),
                       zm=ztest(E['me'][h1], E['me'][h2]))
    r['first_full_gs'] = int(E['sgs'][E['s0'] & E['me']].min()) if (E['s0'] & E['me']).any() else -1
    # first 500-bin where P(full) >= 10% / 20%
    r['reach'] = {}
    for thr in (5, 10, 20, 25):
        hit = [lo for lo in range(0, 9400, 500) if (lambda m: (m & E['s0']).sum() > 20 and 100 * E['me'][m & E['s0']].mean() >= thr)(
            (E['sgs'] >= lo) & (E['sgs'] <= min(lo + 499, HI)))]
        r['reach'][thr] = hit[0] if hit else -1
    res[tag] = r

json.dump(res, open(C + '../outcomes.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else float(x))


def line(t, s):
    return (f"{t:4s} full {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] (clean {s['full_clean']}) | me {s['me']:5.1f}% "
            f"[{s['me_ci'][0]:4.1f},{s['me_ci'][1]:4.1f}] | me(start<rise2) {s['me_pre']:5.1f}% [{s['me_pre_ci'][0]:4.1f},{s['me_pre_ci'][1]:4.1f}] n {s['pre_n']}"
            f" | len {s['L']:5.1f} (s0 {s['L_s0']:5.1f}) | eps {s['eps']} | timeouts {s['to']} | ret {s['ret']:.2f}")


for k, ttl in [('A', 'A: late 40% (first-row gs >= row 0.6-quantile), as pilot_compare'), ('B', f'B: censoring-safe, start gs in [{LO},{HI}]'), ('WHOLE', 'whole collection')]:
    print(f'\n== {ttl}')
    for t in TAGS: print(line(t, res[t][k]) + (f"  q60={res[t]['q60']:.0f}" if k == 'A' else ''))
for k, ttl in [('hA', 'A, all rows'), ('hB', 'B, all rows'), ('hB0', 'B, rows of start-0 episodes'), ('hBset', 'B, rows with episode step >= 15')]:
    print(f'\n== hazard per 100 rows [95% CI], {ttl} || reward/row')
    for t in TAGS:
        o = res[t][k]
        print(f'{t:4s} ' + ' '.join(f"{s}:{o[s]['h']:.2f}[{o[s]['ci'][0]:.2f},{o[s]['ci'][1]:.2f}]" for s in o) + ' || ' + ' '.join(f"{o[s]['rew']:.3f}" for s in o))
print('\n== counts k/n, A (for pilot_compare comparison)')
for t in TAGS: print(f'{t:4s} ' + ' '.join(f"{s}:{res[t]['hA'][s]['k']}/{res[t]['hA'][s]['n']}" for s in ALL))
print('\n== B start-0 episodes: implied P(full) from constant segment hazards vs observed; rows held at mts0 p50/p95; survival to segment end (%)')
for t in TAGS:
    r = res[t]
    print(f"{t:4s} implied {r['implied_full']:.1f}% obs {r['B']['full_pct']:.1f}% | hold0 {r['hold0'][0]:.0f}/{r['hold0'][1]:.0f} | surv " + ' '.join(f"{s} {v:.1f}" for s, v in r['surv_s0'].items()))
print('\n== B failure location (bad-tracking last row, clip frame): count (share %) -- start-0 | all')
for t in TAGS:
    r = res[t]
    print(f"{t:4s} s0:  " + ' '.join(f"{s} {v[0]} ({v[1]:.0f}%)" for s, v in r['fail_s0'].items()))
    print(f"     all: " + ' '.join(f"{s} {v[0]} ({v[1]:.0f}%)" for s, v in r['fail_all'].items()))
print('     15-frame bins from clip -100 (all B bad-tracking ends):')
for t in TAGS: print(f"{t:4s} " + ' '.join(f'{v}' for v in res[t]['fail_hist15']))
print('\n== deciles by start gs (hazards by row gs): full | me | me(start<rise2) | len | rew/row | hazards desc1 hold1 rise1 carry desc2 hold2 rise2')
for t in TAGS:
    print(f'-- {t} (first full run at start gs {res[t]["first_full_gs"]}; first 500-bin with P(full) >= 5/10/20/25%: {res[t]["reach"]})')
    for k, s in enumerate(res[t]['dec']):
        print(f"  d{k} {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] me {s['me']:5.1f} pre {s['me_pre']:5.1f} len {s['L']:6.1f} rew {s['rew']:.4f} | " + ' '.join(f'{h:5.2f}' for h in s['haz']))
print('\n== 500-step bins of start gs from 4000: full% (k/n) | me% | len | hazards hold1 rise1 carry desc2 hold2 rise2')
for t in TAGS:
    print(f'-- {t}')
    for b in res[t]['bins']:
        print(f"   {b['lo']:5d}: {b['full_pct']:5.1f}% ({b['full']:3d}/{b['s0']:<3d}) me {b['me']:5.1f} len {b['L']:5.1f} | " + ' '.join(f'{h:5.2f}' for h in b['haz'][1:]))
print('\n== OLS slopes per 1000 steps (HC0 SE), start gs up to 9399; fit value at 9400')
for t in TAGS:
    for lo, s in res[t]['slopes'].items():
        print(f"{t:4s} from {lo}: P(full|s0) {s['full'][0]:+6.2f} +- {s['full'][1]:.2f} pp/1k (n {s['n0']}, fit@9400 {s['full'][2]:.1f}%) | me {s['me'][0]:+5.2f} +- {s['me'][1]:.2f} (fit@9400 {s['me'][2]:.1f}%) | len {s['L'][0]:+6.1f} +- {s['L'][1]:.1f}")
print('\n== halves of B: [6000,7699] vs [7700,9399]: start-0 P(full); all-episode me%')
for t in TAGS:
    h = res[t]['halves']
    print(f"{t:4s} full {h['full1']:.1f}% (n {h['n1']}) -> {h['full2']:.1f}% (n {h['n2']}) z {h['zf']:+.2f} | me {h['me1']:.1f} -> {h['me2']:.1f} z {h['zm']:+.2f}")
