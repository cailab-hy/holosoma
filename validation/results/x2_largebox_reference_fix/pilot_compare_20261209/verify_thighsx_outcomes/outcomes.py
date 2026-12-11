"""Own outcome metrics: full runs from step 0, motion-end rates, mean length, segment hazards, deciles, slopes."""
import json, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
OFF = 100
SEG = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
EXT = {'pre': (-100, 0), 'app': (325, 424)}
R2 = 285 + OFF
SAFE_LO, SAFE_HI = 6000, 9399
TAGS = ['THX', 'CAP', 'W48', 'G1']


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def pois_ci(k, n):  # per 100 rows, approx (Garwood via chi2 would need scipy) -> use exact-ish Wilson-score on rate
    lo, hi = wilson(k, n); return lo, hi


def load(tag):
    d = dict(np.load(C + f'scal_{tag}.npz'))
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; last = en - 1
    E = dict(st=st, last=last, L=en - st, smts=d['motion_time_step'][st], sgs=d['next_global_step'][st], lgs=d['next_global_step'][last],
             me=d['next_done_motion_ends'][last].astype(bool), bt=d['next_done_bad_tracking'][last].astype(bool),
             to=d['next_done_timeout'][last].astype(bool), lmts=d['motion_time_step'][last], ret=d['episode_return'][st])
    E['s0'] = E['smts'] == 0
    rowep = np.repeat(np.arange(len(st)), E['L'])
    return d, E, rowep


def ep(E, m):
    s0 = m & E['s0']; full = s0 & E['me']; pre = m & (E['smts'] < R2)
    return dict(eps=int(m.sum()), s0=int(s0.sum()), full=int(full.sum()), full_pct=100 * full.sum() / max(s0.sum(), 1), full_ci=wilson(full.sum(), s0.sum()),
                strict=int((full & ~E['bt']).sum()), to_s0=int((s0 & E['to']).sum()), to_all=int((m & E['to']).sum()),
                me_pct=100 * E['me'][m].mean(), me_ci=wilson(E['me'][m].sum(), m.sum()), pre_n=int(pre.sum()), me_pre=100 * E['me'][pre].mean(),
                me_pre_ci=wilson(E['me'][pre].sum(), pre.sum()),
                len=float(E['L'][m].mean()), len_s0=float(E['L'][s0].mean()) if s0.any() else np.nan, ret=float(E['ret'][m].mean()))


def seg(d, rows, segs):
    clip = d['motion_time_step'] - OFF; bt = d['next_done_bad_tracking'].astype(bool)
    o = {}
    for s, (a, b) in segs.items():
        m = rows & (clip >= a) & (clip < b)
        n = int(m.sum()); k = int(bt[m].sum())
        o[s] = dict(n=n, k=k, haz=100 * k / max(n, 1), ci=wilson(k, n), rew=float(d['rewards'][m].mean()) if n else np.nan)
    return o


def ols_hc0(x, y):
    X = np.c_[np.ones_like(x), x]; beta = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X); V = XtXi @ (X.T * r ** 2) @ X @ XtXi
    return beta, np.sqrt(np.diag(V))


res = {}
for tag in TAGS:
    d, E, rowep = load(tag)
    gs = d['next_global_step']
    q60 = float(np.quantile(gs, 0.6)); lateA = gs >= q60
    rowsB = (gs >= SAFE_LO) & (gs <= SAFE_HI)
    mA = lateA[E['st']]; mB = (E['sgs'] >= SAFE_LO) & (E['sgs'] <= SAFE_HI)
    r = dict(q60=q60, A=ep(E, mA), B=ep(E, mB), ALL=ep(E, np.ones(len(E['st']), bool)),
             A_seg=seg(d, lateA, {**SEG, **EXT}), B_seg=seg(d, rowsB, {**SEG, **EXT}))
    s0row = E['s0'][rowep]
    r['B_seg_s0'] = seg(d, rowsB & s0row, {**SEG, **EXT})
    # stall at mts 0 (start hold) length for start-0 episodes in B
    mts = d['motion_time_step']
    nz = np.add.reduceat((mts == 0).astype(np.int64), E['st'])
    r['B_s0_hold'] = dict(p50=float(np.median(nz[mB & E['s0']])), p95=float(np.percentile(nz[mB & E['s0']], 95)), max=int(nz[mB & E['s0']].max()))
    # implied full-run probability from start-0 hazards (product over frames), B window
    surv = 1.0
    for s, (a, b) in {**SEG, **EXT}.items():
        surv *= (1 - r['B_seg_s0'][s]['haz'] / 100) ** (b - a)
    r['B_implied'] = 100 * surv
    # failure location of start-0 episodes (B)
    f = mB & E['s0'] & E['bt']; lc = E['lmts'][f] - OFF
    r['B_fail_where_s0'] = {s: int(((lc >= a) & (lc < b)).sum()) for s, (a, b) in {**EXT, **SEG}.items()}
    f = mB & E['bt']; lc = E['lmts'][f] - OFF
    r['B_fail_where_all'] = {s: int(((lc >= a) & (lc < b)).sum()) for s, (a, b) in {**EXT, **SEG}.items()}
    # deciles
    dec = []
    for k in range(10):
        lo, hi = 1000 * k, min(1000 * k + 999, SAFE_HI)
        m = (E['sgs'] >= lo) & (E['sgs'] <= hi); rw = (gs >= lo) & (gs <= hi)
        x = ep(E, m); sg = seg(d, rw, SEG); x['haz'] = [sg[s]['haz'] for s in SEG]; x['rew'] = float(d['rewards'][rw].mean())
        if k == 9:
            m2 = E['sgs'] >= 9000; y = ep(E, m2); x['unc'] = (y['full_pct'], y['me_pct'], y['len'])
        dec.append(x)
    r['dec'] = dec
    bins = []
    for lo in range(5000, 9400, 500):
        hi = min(lo + 499, SAFE_HI); m = (E['sgs'] >= lo) & (E['sgs'] <= hi); x = ep(E, m); x['lo'] = lo; bins.append(x)
    r['bins'] = bins
    sl = {}
    for lo in (5000, 6000, 7000, 8000):
        m = E['s0'] & (E['sgs'] >= lo) & (E['sgs'] <= SAFE_HI)
        b_, se_ = ols_hc0(E['sgs'][m] / 1000., 100 * E['me'][m].astype(float))
        m2 = (E['sgs'] >= lo) & (E['sgs'] <= SAFE_HI)
        b2, se2 = ols_hc0(E['sgs'][m2] / 1000., 100 * E['me'][m2].astype(float))
        b3, se3 = ols_hc0(E['sgs'][m2] / 1000., E['L'][m2].astype(float))
        sl[lo] = dict(n=int(m.sum()), full=(b_[1], se_[1], b_[0] + b_[1] * 9.4), me=(b2[1], se2[1]), len=(b3[1], se3[1]))
    r['slopes'] = sl
    # two-halves comparison inside the safe window: [6000,7699] vs [7700,9399]
    h1 = E['s0'] & (E['sgs'] >= 6000) & (E['sgs'] <= 7699); h2 = E['s0'] & (E['sgs'] >= 7700) & (E['sgs'] <= SAFE_HI)
    p1, p2 = E['me'][h1].mean(), E['me'][h2].mean(); n1, n2 = h1.sum(), h2.sum()
    pp = (E['me'][h1].sum() + E['me'][h2].sum()) / (n1 + n2); z = (p2 - p1) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    r['halves'] = dict(p1=100 * p1, n1=int(n1), p2=100 * p2, n2=int(n2), z=float(z))
    # per 100-step motion-end share of terminations (all episodes, by end step) -> comparable to the training log's done reason
    endb = E['lgs'] // 100
    r['me_by_end100'] = [float(E['me'][endb == k].mean()) if (endb == k).any() else np.nan for k in range(101)]
    res[tag] = r

json.dump(res, open(C + '../outcomes.json', 'w'), indent=1, default=lambda x: float(x) if np.isscalar(x) else list(map(float, x)))

def L(tag, s):
    return (f"{tag:4s} full {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] strict {s['strict']} to(s0) {s['to_s0']}"
            f" | me% {s['me_pct']:5.1f} [{s['me_ci'][0]:4.1f},{s['me_ci'][1]:4.1f}] pre-rise2 {s['me_pre']:5.1f} [{s['me_pre_ci'][0]:4.1f},{s['me_pre_ci'][1]:4.1f}] (n {s['pre_n']})"
            f" | len {s['len']:6.1f} (s0 {s['len_s0']:6.1f}) | eps {s['eps']} | ret {s['ret']:.2f}")
for key, ttl in [('A', 'A: late 40% (row gs >= 0.6-quantile; episode by its first row)'), ('B', f'B: censoring-safe, episode start gs in [{SAFE_LO},{SAFE_HI}]'), ('ALL', 'whole collection')]:
    print(f'\n== {ttl}')
    for t in TAGS: print(L(t, res[t][key]) + (f"  q60 {res[t]['q60']:.0f}" if key == 'A' else ''))
for key, ttl in [('A_seg', 'hazard per 100 rows (bad-tracking), late 40%'), ('B_seg', 'hazard per 100 rows, safe window'), ('B_seg_s0', 'hazard, safe window, start-0 episodes only')]:
    print(f'\n== {ttl}  [95% CI]  || reward/row')
    for t in TAGS:
        o = res[t][key]
        print(f'{t:4s} ' + ' '.join(f"{s}:{o[s]['haz']:.2f}[{o[s]['ci'][0]:.2f},{o[s]['ci'][1]:.2f}]" for s in o) + ' || ' + ' '.join(f"{o[s]['rew']:.3f}" for s in o))
print('\n== segment rows/terminations (late 40%)')
for t in TAGS:
    o = res[t]['A_seg']; print(f'{t:4s} ' + ' '.join(f"{s}:{o[s]['k']}/{o[s]['n']}" for s in o))
print('\n== start-0 (safe window): implied P(full) from hazards, start hold at mts 0, failure location')
for t in TAGS:
    print(f"{t:4s} implied {res[t]['B_implied']:.1f}% vs observed {res[t]['B']['full_pct']:.1f}% | hold@0 p50 {res[t]['B_s0_hold']['p50']:.0f} p95 {res[t]['B_s0_hold']['p95']:.0f} max {res[t]['B_s0_hold']['max']} | s0 fails {res[t]['B_fail_where_s0']} | all fails {res[t]['B_fail_where_all']}")
print('\n== deciles (episode start gs; row gs for hazards); d9 truncated at 9399')
for t in TAGS:
    print(f'-- {t}')
    for k, s in enumerate(res[t]['dec']):
        print(f"  d{k} full {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] me {s['me_pct']:5.1f} preR2 {s['me_pre']:5.1f} len {s['len']:6.1f} rew {s['rew']:.4f} | haz " + ' '.join(f'{h:5.2f}' for h in s['haz'])
              + (f"  (uncensored >=9000: full {s['unc'][0]:.1f}% me {s['unc'][1]:.1f} len {s['unc'][2]:.1f})" if k == 9 else ''))
print('\n== 500-step bins from 5000 (episode start gs)')
for t in TAGS:
    print(f'-- {t}: ' + ' | '.join(f"{b['lo']//100}: {b['full_pct']:4.1f}% ({b['full']}/{b['s0']}) me {b['me_pct']:4.1f} len {b['len']:5.1f}" for b in res[t]['bins']))
print('\n== slopes per 1000 steps (OLS, HC0 SE), up to 9399')
for t in TAGS:
    for lo, s in res[t]['slopes'].items():
        print(f"{t:4s} from {lo}: P(full|s0) {s['full'][0]:+5.2f} +- {s['full'][1]:.2f} pp/1k (n {s['n']}, fit at 9400 {s['full'][2]:.1f}%) | me% {s['me'][0]:+5.2f} +- {s['me'][1]:.2f} | len {s['len'][0]:+6.1f} +- {s['len'][1]:.1f}")
print('\n== halves of the safe window (start-0 episodes): P(full) [6000,7699] vs [7700,9399]')
for t in TAGS:
    h = res[t]['halves']; print(f"{t:4s} {h['p1']:.1f}% (n {h['n1']}) -> {h['p2']:.1f}% (n {h['n2']}), z {h['z']:+.2f}")
