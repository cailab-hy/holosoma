"""Waist-pitch state per segment (B rows, episodes started >= 30 frames earlier) for HP / GM / W48 from own scans,
and the bad-tracking hazard of rows whose waist-pitch target sits at the extension bound vs not."""
import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
CFG = {'HP': 0.64, 'GM': 0.64, 'W48': 0.886}
SEG = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
for t, bnd in CFG.items():
    h = np.load(C + f'health_{t}.npz'); z = np.load(C + f'c1d_{t}.npz')
    pa, po, pt, qd = h['p_a'], h['p_obs'], h['p_true'], h['p_qd']
    gs = z['next_global_step']; mts = z['motion_time_step'].astype(np.int64); clip = mts - 100; bt = z['next_done_bad_tracking'].astype(bool)
    eid = z['episode_id']; N = len(eid); b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; L = np.diff(np.r_[st, N])
    smts = np.repeat(mts[st], L)
    tau = 40 * (pa - po) - 5 * qd; atb = pa <= -0.98 * bnd
    base = (gs >= 6000) & (gs <= 9399) & (smts <= mts - 30)
    allB = (gs >= 6000) & (gs <= 9399)
    print(f'== {t} (bound {bnd})')
    for s, (a, c) in SEG.items():
        m = base & (clip >= a) & (clip < c); mm = allB & (clip >= a) & (clip < c)
        h1 = 100 * bt[mm & atb].mean() if (mm & atb).any() else np.nan; h0 = 100 * bt[mm & ~atb].mean()
        print(f'   {s:6s} tgt@bound {100*atb[m].mean():5.1f}% | q>0.9stop {100*(pt[m] > 0.2826).mean():5.1f}% | q p50 {np.median(pt[m]):+.3f} p90 {np.percentile(pt[m], 90):+.3f} | '
              f'tau p50 {np.median(tau[m]):+5.1f} p5 {np.percentile(tau[m], 5):+5.1f} | |tau|>=48 {100*(np.abs(tau[m]) >= 48).mean():4.1f}% | ceil p50 {np.median(40*(bnd + po[m])):4.1f}'
              f' | hazard/100 rows: tgt@bound {h1:5.2f} (n {int((mm & atb).sum())}) vs not {h0:5.2f}')
