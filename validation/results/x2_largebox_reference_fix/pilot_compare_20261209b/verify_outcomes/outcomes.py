"""Own outcome metrics for GM vs BASE/W48/G1/CAP/THX.
Episode = contiguous run of episode_id. start-0 = motion_time_step of first row == 0. full = start-0 & motion end.
Windows: A = late 40% (episode by first-row next_global_step >= row 0.6-quantile; rows by row gs), as pilot_compare;
         B = censoring-safe: episode start gs in [6000, 9399] (rows: gs in [6000, 9399]).
Hazard = 100 * bad-tracking terminations / rows in clip segment (clip frame = mts - 100)."""
import json, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
OFF = 100
SEG = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
ALLSEG = {'pre': (-100, 0), **SEG, 'app': (325, 425)}
R2 = 285 + OFF
LO, HI = 6000, 9399
TAGS = ['GM', 'BASE', 'W48', 'G1', 'CAP', 'THX']


def wil(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def episodes(d):
    eid = d['episode_id']; N = len(eid)
    cut = np.flatnonzero(eid[1:] != eid[:-1]) + 1
    st = np.r_[0, cut]; en = np.r_[cut, N]; la = en - 1
    E = dict(st=st, la=la, L=en - st, smts=d['motion_time_step'][st], lmts=d['motion_time_step'][la],
             sgs=d['next_global_step'][st], lgs=d['next_global_step'][la],
             me=d['next_done_motion_ends'][la].astype(bool), bt=d['next_done_bad_tracking'][la].astype(bool),
             to=d['next_done_timeout'][la].astype(bool), ret=d['episode_return'][st])
    E['s0'] = E['smts'] == 0
    E['uniq'] = len(np.unique(eid)) == len(st)
    return E


def summ(E, m):
    s0 = m & E['s0']; full = s0 & E['me']; pre = m & (E['smts'] < R2)
    return dict(eps=int(m.sum()), s0=int(s0.sum()), s0_share=100 * s0.sum() / max(m.sum(), 1), full=int(full.sum()),
                full_pct=100 * full.sum() / max(s0.sum(), 1), full_ci=wil(full.sum(), s0.sum()),
                me_pct=100 * E['me'][m].mean(), me_ci=wil(E['me'][m].sum(), m.sum()),
                pre_n=int(pre.sum()), me_pre=100 * E['me'][pre].mean(), me_pre_ci=wil(E['me'][pre].sum(), pre.sum()),
                to=int((m & E['to']).sum()), L=float(E['L'][m].mean()), L_s0=float(E['L'][s0].mean()) if s0.any() else float('nan'),
                ret=float(E['ret'][m].mean()))


def hazards(d, rows):
    clip = d['motion_time_step'].astype(np.int64) - OFF; bt = d['next_done_bad_tracking'].astype(bool); r = d['rewards']
    out = {}
    for s, (a, b) in ALLSEG.items():
        m = rows & (clip >= a) & (clip < b); n = int(m.sum()); k = int(bt[m].sum())
        out[s] = dict(n=n, k=k, h=100 * k / max(n, 1), ci=wil(k, n), rew=float(r[m].mean()) if n else float('nan'))
    return out


def ols(x, y):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    Xi = np.linalg.inv(X.T @ X); V = Xi @ (X.T * e ** 2) @ X @ Xi
    return b, np.sqrt(np.diag(V))


res = {}
for tag in TAGS:
    d = dict(np.load(C + f'scal_{tag}.npz')); E = episodes(d); gs = d['next_global_step']
    rowep = np.repeat(np.arange(len(E['st'])), E['L'])
    q60 = float(np.quantile(gs, 0.6))
    mA = E['sgs'] >= q60; mB = (E['sgs'] >= LO) & (E['sgs'] <= HI)
    rA = gs >= q60; rB = (gs >= LO) & (gs <= HI)
    r = dict(q60=q60, uniq=E['uniq'], n_eps=len(E['st']), A=summ(E, mA), B=summ(E, mB), ALL=summ(E, np.ones(len(E['st']), bool)),
             hA=hazards(d, rA), hB=hazards(d, rB), hB0=hazards(d, rB & E['s0'][rowep]))
    # implied P(full) from start-0 hazards in B (constant hazard per segment)
    p = 1.0
    for s, (a, b) in ALLSEG.items(): p *= (1 - r['hB0'][s]['h'] / 100) ** (b - a)
    r['implied'] = 100 * p
    # failure location
    lc = E['lmts'].astype(np.int64) - OFF
    for key, msk in [('fail_s0', mB & E['s0'] & E['bt']), ('fail_all', mB & E['bt'])]:
        r[key] = {s: int((msk & (lc >= a) & (lc < b)).sum()) for s, (a, b) in ALLSEG.items()}
    # start-hold at mts 0 for start-0 episodes
    nz = np.add.reduceat((d['motion_time_step'] == 0).astype(np.int64), E['st'])
    sel = mB & E['s0']; r['hold0'] = (float(np.median(nz[sel])), float(np.percentile(nz[sel], 95))) if sel.any() else (np.nan, np.nan)
    # deciles by start gs
    dec = []
    for k in range(10):
        lo, hi = 1000 * k, min(1000 * k + 999, HI)
        m = (E['sgs'] >= lo) & (E['sgs'] <= hi); rw = (gs >= lo) & (gs <= hi)
        x = summ(E, m); h = hazards(d, rw); x['haz'] = [h[s]['h'] for s in SEG]; x['rew'] = float(d['rewards'][rw].mean())
        dec.append(x)
    r['dec'] = dec
    r['bins'] = []
    for lo in range(5000, 9400, 500):
        hi = min(lo + 499, HI); m = (E['sgs'] >= lo) & (E['sgs'] <= hi); x = summ(E, m); x['lo'] = lo; r['bins'].append(x)
    sl = {}
    for lo in (6000, 7000, 8000):
        m0 = E['s0'] & (E['sgs'] >= lo) & (E['sgs'] <= HI); m = (E['sgs'] >= lo) & (E['sgs'] <= HI)
        bf, sf = ols(E['sgs'][m0] / 1000., 100. * E['me'][m0]); bm, sm = ols(E['sgs'][m] / 1000., 100. * E['me'][m])
        bl, sL = ols(E['sgs'][m] / 1000., E['L'][m].astype(float))
        sl[lo] = dict(n0=int(m0.sum()), full=(bf[1], sf[1], bf[0] + 9.4 * bf[1]), me=(bm[1], sm[1]), L=(bl[1], sL[1]))
    r['slopes'] = sl
    h1 = E['s0'] & (E['sgs'] >= 6000) & (E['sgs'] <= 7699); h2 = E['s0'] & (E['sgs'] >= 7700) & (E['sgs'] <= HI)
    a1, a2 = E['me'][h1], E['me'][h2]; pp = (a1.sum() + a2.sum()) / (len(a1) + len(a2))
    r['halves'] = dict(p1=100 * a1.mean(), n1=len(a1), p2=100 * a2.mean(), n2=len(a2),
                       z=float((a2.mean() - a1.mean()) / np.sqrt(pp * (1 - pp) * (1 / len(a1) + 1 / len(a2)))))
    g1 = (E['sgs'] >= 6000) & (E['sgs'] <= 7699); g2 = (E['sgs'] >= 7700) & (E['sgs'] <= HI)
    b1, b2 = E['me'][g1], E['me'][g2]; pp = (b1.sum() + b2.sum()) / (len(b1) + len(b2))
    r['halves_me'] = dict(p1=100 * b1.mean(), p2=100 * b2.mean(), z=float((b2.mean() - b1.mean()) / np.sqrt(pp * (1 - pp) * (1 / len(b1) + 1 / len(b2)))))
    # first 1000-step block where start-0 full-run rate first >= 1%, 10%, 25%
    r['first_full_gs'] = int(E['sgs'][E['s0'] & E['me']].min()) if (E['s0'] & E['me']).any() else -1
    res[tag] = r

json.dump(res, open(C + '../outcomes.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else (list(map(float, x)) if hasattr(x, '__len__') else float(x)))


def line(t, s):
    return (f"{t:4s} full {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] | me {s['me_pct']:5.1f}% "
            f"[{s['me_ci'][0]:4.1f},{s['me_ci'][1]:4.1f}] | me(start<rise2) {s['me_pre']:5.1f}% [{s['me_pre_ci'][0]:4.1f},{s['me_pre_ci'][1]:4.1f}] n {s['pre_n']}"
            f" | len {s['L']:5.1f} (s0 {s['L_s0']:5.1f}) | eps {s['eps']} s0 share {s['s0_share']:.1f}% | timeouts {s['to']} | ret {s['ret']:.2f}")


for k, ttl in [('A', 'A: late 40% (first-row gs >= row 0.6-quantile)'), ('B', f'B: censoring-safe, start gs in [{LO},{HI}]'), ('ALL', 'whole collection')]:
    print(f'\n== {ttl}')
    for t in TAGS: print(line(t, res[t][k]) + (f"  q60={res[t]['q60']:.0f}" if k == 'A' else ''))
for k, ttl in [('hA', 'hazard /100 rows, A'), ('hB', 'hazard /100 rows, B'), ('hB0', 'hazard /100 rows, B, start-0 episodes')]:
    print(f'\n== {ttl} [95% CI] || reward/row')
    for t in TAGS:
        o = res[t][k]
        print(f'{t:4s} ' + ' '.join(f"{s}:{o[s]['h']:.2f}[{o[s]['ci'][0]:.2f},{o[s]['ci'][1]:.2f}]" for s in o) + ' || ' + ' '.join(f"{o[s]['rew']:.3f}" for s in o))
print('\n== counts k/n, A')
for t in TAGS: print(f'{t:4s} ' + ' '.join(f"{s}:{res[t]['hA'][s]['k']}/{res[t]['hA'][s]['n']}" for s in ALLSEG))
print('\n== B start-0: implied P(full) from hazards vs observed; hold at mts0 p50/p95; failure location (start-0 | all)')
for t in TAGS:
    r = res[t]; print(f"{t:4s} implied {r['implied']:.1f}% obs {r['B']['full_pct']:.1f}% | hold0 {r['hold0'][0]:.0f}/{r['hold0'][1]:.0f} | s0 {r['fail_s0']} | all {r['fail_all']}")
print('\n== deciles by start gs (hazards by row gs): full | me | me(start<rise2) | len | rew/row | hazards desc1 hold1 rise1 carry desc2 hold2 rise2')
for t in TAGS:
    print(f'-- {t} (first full run starts at gs {res[t]["first_full_gs"]})')
    for k, s in enumerate(res[t]['dec']):
        print(f"  d{k} {s['full']:4d}/{s['s0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] me {s['me_pct']:5.1f} pre {s['me_pre']:5.1f} len {s['L']:6.1f} rew {s['rew']:.4f} | " + ' '.join(f'{h:5.2f}' for h in s['haz']))
print('\n== 500-step bins of start gs from 5000: full% (k/n) me% len')
for t in TAGS:
    print(f'-- {t}: ' + ' | '.join(f"{b['lo']//100}: {b['full_pct']:4.1f}% ({b['full']}/{b['s0']}) me {b['me_pct']:4.1f} len {b['L']:5.1f}" for b in res[t]['bins']))
print('\n== OLS slopes per 1000 steps (HC0 SE) up to 9399')
for t in TAGS:
    for lo, s in res[t]['slopes'].items():
        print(f"{t:4s} from {lo}: P(full|s0) {s['full'][0]:+6.2f} +- {s['full'][1]:.2f} pp/1k (n {s['n0']}, fit@9400 {s['full'][2]:.1f}%) | me {s['me'][0]:+5.2f} +- {s['me'][1]:.2f} | len {s['L'][0]:+6.1f} +- {s['L'][1]:.1f}")
print('\n== halves of B: start-0 P(full) [6000,7699] vs [7700,9399]; all-episode me%')
for t in TAGS:
    h = res[t]['halves']; g = res[t]['halves_me']
    print(f"{t:4s} full {h['p1']:.1f}% (n {h['n1']}) -> {h['p2']:.1f}% (n {h['n2']}) z {h['z']:+.2f} | me {g['p1']:.1f} -> {g['p2']:.1f} z {g['z']:+.2f}")
