"""Own recomputation of outcome metrics for W48 / CAP / G1 / BASE from cached scalar columns."""
import json, numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
OFF = 100
SEGS = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
EXTRA = {'prepend': (-100, 0), 'append': (325, 425)}
RISE2_MTS = 285 + OFF
GMAX, SAFE = 10000, 10000 - 601  # rows with gs <= SAFE belong to episodes whose end is observed


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - h), 100 * (c + h))


def load(tag):
    d = dict(np.load(C + f'scal_{tag}.npz'))
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1
    st = np.r_[0, b]; en = np.r_[b, N]
    E = dict(st=st, last=en - 1, L=en - st, smts=d['motion_time_step'][st], sgs=d['next_global_step'][st],
             me=d['next_done_motion_ends'][en - 1].astype(bool), bt=d['next_done_bad_tracking'][en - 1].astype(bool),
             to=d['next_done_timeout'][en - 1].astype(bool), lmts=d['motion_time_step'][en - 1])
    E['start0'] = E['smts'] == 0
    epstep = np.arange(N) - np.repeat(st, en - st)  # 0-based index within episode
    epstart0 = np.repeat(E['start0'], en - st)
    return d, E, epstep, epstart0


def ep_stats(E, m):
    s0 = m & E['start0']; full = s0 & E['me']
    pre = m & (E['smts'] < RISE2_MTS)
    lo, hi = wilson(full.sum(), s0.sum())
    return dict(eps=int(m.sum()), start0=int(s0.sum()), full=int(full.sum()), full_pct=100 * full.sum() / max(s0.sum(), 1), full_ci=(lo, hi),
                full_strict=int((full & ~E['bt']).sum()), timeout_start0=int((s0 & E['to']).sum()),
                me_pct=100 * E['me'][m].mean(), me_pct_pre_rise2=100 * E['me'][pre].mean(), eps_pre_rise2=int(pre.sum()),
                me_pct_start0=100 * E['me'][s0].mean() if s0.any() else np.nan,
                mean_len=float(E['L'][m].mean()), mean_len_start0=float(E['L'][s0].mean()) if s0.any() else np.nan)


def seg_stats(d, rows, segs):
    clip = d['motion_time_step'] - OFF
    bt = d['next_done_bad_tracking'].astype(bool); rew = d['rewards']
    o = {}
    for s, (a, b) in segs.items():
        m = rows & (clip >= a) & (clip < b)
        o[s] = dict(rows=int(m.sum()), bt=int(bt[m].sum()), haz=100 * bt[m].sum() / max(m.sum(), 1), rew=float(rew[m].mean()) if m.any() else np.nan)
    return o


res = {}
for tag in ['W48', 'CAP', 'G1', 'BASE']:
    d, E, epstep, epstart0 = load(tag)
    gs = d['next_global_step']
    q60 = np.quantile(gs, 0.6)
    late_row = gs >= q60
    r = {'q60': float(q60)}
    # (A) the prior definition: row gs >= 0.6-quantile; episode late if its first row is late
    r['A_prior'] = ep_stats(E, late_row[E['st']])
    r['A_prior_segs'] = seg_stats(d, late_row, {**SEGS, **EXTRA})
    r['A_prior_rew_all'] = float(d['rewards'][late_row].mean())
    # (B) censoring-safe: episodes starting in [6000, SAFE]; rows with gs in [6000, SAFE]
    mB = (E['sgs'] >= 6000) & (E['sgs'] <= SAFE)
    rowB = (gs >= 6000) & (gs <= SAFE)
    r['B_safe'] = ep_stats(E, mB)
    r['B_safe_segs'] = seg_stats(d, rowB, {**SEGS, **EXTRA})
    r['B_safe_segs_settled'] = seg_stats(d, rowB & (epstep >= 10), SEGS)
    r['B_safe_segs_start0'] = seg_stats(d, rowB & epstart0, {**SEGS, **EXTRA})
    r['B_safe_rew_all'] = float(d['rewards'][rowB].mean())
    # (C) the full collection
    r['C_all'] = ep_stats(E, np.ones(len(E['st']), bool))
    # implied P(full | start0) from start0-episode segment hazards (per-frame survival product), B window
    o = r['B_safe_segs_start0']; surv = 1.0
    for s in o:
        a, b = {**SEGS, **EXTRA}[s]
        surv *= (1 - o[s]['haz'] / 100) ** (b - a)
    r['B_implied_full_pct'] = 100 * surv
    # where start0 episodes fail (B): clip segment of last row
    s0b = mB & E['start0'] & E['bt']
    lc = E['lmts'][s0b] - OFF
    r['B_start0_fail_where'] = {s: int(((lc >= a) & (lc < b)).sum()) for s, (a, b) in {**EXTRA, **SEGS}.items()}
    # deciles by episode start step (episode-level) and by row step (row-level)
    dec = []
    for k in range(10):
        lo_, hi_ = 1000 * k, min(1000 * (k + 1) - 1, SAFE)
        m = (E['sgs'] >= lo_) & (E['sgs'] <= hi_)
        rw = (gs >= lo_) & (gs <= hi_)
        st_ = ep_stats(E, m); sg = seg_stats(d, rw, SEGS)
        st_['haz'] = {s: sg[s]['haz'] for s in SEGS}; st_['rew_seg'] = {s: sg[s]['rew'] for s in SEGS}
        st_['rew_all'] = float(d['rewards'][rw].mean()); st_['range'] = (lo_, hi_)
        # uncensored version of last decile for reference
        if k == 9:
            m2 = E['sgs'] >= 9000
            st_['uncensored_full_pct'] = ep_stats(E, m2)['full_pct']; st_['uncensored_me_pct'] = ep_stats(E, m2)['me_pct']
            st_['uncensored_len'] = ep_stats(E, m2)['mean_len']
        dec.append(st_)
    r['deciles'] = dec
    # 500-step bins from 5000 on
    bins = []
    for lo_ in range(5000, 9500, 500):
        hi_ = min(lo_ + 499, SAFE)
        m = (E['sgs'] >= lo_) & (E['sgs'] <= hi_)
        rw = (gs >= lo_) & (gs <= hi_)
        st_ = ep_stats(E, m); st_['range'] = (lo_, hi_); st_['rew_all'] = float(d['rewards'][rw].mean())
        bins.append(st_)
    r['bins500'] = bins
    # slope of P(full|start0) vs start step over [5000, SAFE] and [7000, SAFE] (linear prob. model, per 1000 steps)
    for lo_ in (5000, 7000):
        m = E['start0'] & (E['sgs'] >= lo_) & (E['sgs'] <= SAFE)
        x = E['sgs'][m] / 1000.0; y = E['me'][m].astype(float)
        X = np.c_[np.ones_like(x), x]; beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta; XtX = np.linalg.inv(X.T @ X)
        V = XtX @ (X.T * resid ** 2) @ X @ XtX  # HC0
        r[f'slope_full_from{lo_}'] = dict(n=int(m.sum()), slope_pct_per_1k=100 * beta[1], se=100 * np.sqrt(V[1, 1]), level_at_9400=100 * (beta[0] + beta[1] * 9.4))
        # same for motion end rate over all episodes and mean length
        m = (E['sgs'] >= lo_) & (E['sgs'] <= SAFE)
        x = E['sgs'][m] / 1000.0
        for nm, yv in [('me', E['me'][m].astype(float) * 100), ('len', E['L'][m].astype(float))]:
            X = np.c_[np.ones_like(x), x]; beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            resid = yv - X @ beta; XtX = np.linalg.inv(X.T @ X); V = XtX @ (X.T * resid ** 2) @ X @ XtX
            r[f'slope_{nm}_from{lo_}'] = dict(slope_per_1k=beta[1], se=np.sqrt(V[1, 1]))
    res[tag] = r

json.dump(res, open(C + '../outcomes.json', 'w'), indent=1, default=lambda x: float(x) if np.isscalar(x) else list(x))

# ---------- print
def line(tag, s):
    return (f"{tag:5s} full {s['full']:4d}/{s['start0']:<5d} ({s['full_pct']:5.1f}%, CI {s['full_ci'][0]:.1f}-{s['full_ci'][1]:.1f}; strict {s['full_strict']}; start0 timeouts {s['timeout_start0']})"
            f" | me% all {s['me_pct']:5.1f}  pre-rise2 {s['me_pct_pre_rise2']:5.1f} (n={s['eps_pre_rise2']})  | mean len {s['mean_len']:6.1f} (start0 {s['mean_len_start0']:6.1f}) | eps {s['eps']}")
for key, title in [('A_prior', 'A: prior definition (row gs >= 0.6-quantile, episodes by first row)'), ('B_safe', 'B: censoring-safe [6000, 9399]'), ('C_all', 'C: whole collection')]:
    print(f'\n== {title}')
    for tag in res:
        print(line(tag, res[tag][key]) + (f"  q60={res[tag]['q60']:.0f}" if key == 'A_prior' else ''))
for key, title in [('A_prior_segs', 'hazard /100 steps + reward/step, prior window'), ('B_safe_segs', 'same, safe window'),
                   ('B_safe_segs_settled', 'safe window, rows >= 10 steps into episode'), ('B_safe_segs_start0', 'safe window, start-0 episodes only')]:
    print(f'\n== {title}')
    for tag in res:
        o = res[tag][key]
        print(f'{tag:5s} haz ' + ' '.join(f"{s}:{o[s]['haz']:5.2f}" for s in o) + ' || rew ' + ' '.join(f"{o[s]['rew']:.3f}" for s in o))
print('\n== reward per step overall: prior window / safe window')
for tag in res: print(f"{tag:5s} {res[tag]['A_prior_rew_all']:.4f} / {res[tag]['B_safe_rew_all']:.4f}; implied P(full|start0) from start0 hazards {res[tag]['B_implied_full_pct']:.1f}% vs observed {res[tag]['B_safe']['full_pct']:.1f}%; start0 failure location {res[tag]['B_start0_fail_where']}")
print('\n== deciles by start step (episode-level) / row step (hazards); decile 9 truncated at 9399')
for tag in res:
    print(f'-- {tag}')
    for k, s in enumerate(res[tag]['deciles']):
        print(f"  d{k} full {s['full']:4d}/{s['start0']:<5d} {s['full_pct']:5.1f}% [{s['full_ci'][0]:4.1f},{s['full_ci'][1]:4.1f}] me% {s['me_pct']:5.1f} preR2 {s['me_pct_pre_rise2']:5.1f} len {s['mean_len']:6.1f} rew {s['rew_all']:.4f} | haz " +
              ' '.join(f"{v:5.2f}" for v in s['haz'].values()) + (f"  (uncensored d9: full {s['uncensored_full_pct']:.1f}% me {s['uncensored_me_pct']:.1f} len {s['uncensored_len']:.1f})" if k == 9 else ''))
print('\n== 500-step bins (episode start step)')
for tag in res:
    print(f'-- {tag}: ' + ' | '.join(f"{s['range'][0]//100}: {s['full_pct']:4.1f}% ({s['full']}/{s['start0']}) me {s['me_pct']:4.1f} len {s['mean_len']:5.1f}" for s in res[tag]['bins500']))
print('\n== slopes (per 1000 steps, HC0 SE)')
for tag in res:
    for lo_ in (5000, 7000):
        a = res[tag][f'slope_full_from{lo_}']; b = res[tag][f'slope_me_from{lo_}']; c = res[tag][f'slope_len_from{lo_}']
        print(f"{tag:5s} from {lo_}: P(full|start0) slope {a['slope_pct_per_1k']:+.2f} +- {a['se']:.2f} pp/1k (n={a['n']}, fitted level at 9400 {a['level_at_9400']:.1f}%) | me% slope {b['slope_per_1k']:+.2f} +- {b['se']:.2f} | len slope {c['slope_per_1k']:+.1f} +- {c['se']:.1f}")
