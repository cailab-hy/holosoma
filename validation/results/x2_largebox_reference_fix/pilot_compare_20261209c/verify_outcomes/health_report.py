import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
SC = ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'mc_return', 'episode_return']
SCALE = np.array([2.8680, 2.9060, 3.4300, 1.7383, 0.8160, 0.2620, 2.8680, 2.9060, 3.4300, 1.7383, 0.8160, 0.2625, 3.4300, 0.6400, 0.4880, 3.2800, 2.7930,
                  2.5560, 2.0556, 2.5560, 0.5580, 1.5710, 3.2800, 2.7930, 2.5560, 2.0556, 2.5560, 0.5580, 1.5710])  # FastSAC scaling, HP log line 247
BND, EFF, KP, KD, STOP = 0.64, 48.0, 40.0, 5.0, 0.314
W = {'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325)}
h = dict(np.load(C + 'health_HP.npz')); z = np.load(C + 'c1d_HP.npz'); s = {k: z[k] for k in z.files}
N = len(h['p_a']); gs = s['next_global_step']; mts = s['motion_time_step'].astype(np.int64); clip = mts - 100
eid = s['episode_id']; b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; L = en - st; la = en - 1
rowep = np.repeat(np.arange(len(st)), L); smts = mts[st][rowep]
print(f'===== HP rows {N}')
print('non-finite: ' + ', '.join(f"{k} {int(h['nf_' + k])}" for k in ARR + SC))
for a in ARR:
    rm = h['rm_' + a]; print(f'  {a:25s} row max|x| p50 {np.median(rm):6.2f} p99.9 {np.percentile(rm, 99.9):6.2f} max {rm.max():6.2f}')
print(f"|dof_pos-default| max {h['q_max'].max():.2f}; |dof_vel| max {h['qd_max'].max():.1f} (p99.99 {np.percentile(h['qd_max'], 99.99):.1f}); rows |dof_vel|>40: {int((h['qd_max'] > 40).sum())}")
am = np.maximum(np.abs(h['lo_actions']), np.abs(h['hi_actions'])); r = am / SCALE
print(f'per-joint |action| max / FastSAC scaling: max {r.max():.4f}; joints >= 0.999 of bound: {np.flatnonzero(r >= 0.999).tolist()}; any > 1+1e-4: {bool((r > 1 + 1e-4).any())}')
cc, co = h['cc'], h['co']
print(f"within-episode continuity: max|next_critic[i]-critic[i+1]| {np.nanmax(cc):.2g}, max|next_obs[i]-obs[i+1]| {np.nanmax(co):.2g}, pairs {int(np.isfinite(cc).sum())}")
print(f"torso_link 6D (body 7) in anchor frame vs I: max {np.nanmax(h['torsoI']):.2e}")
pa, po, pt, pqd = h['p_a'], h['p_obs'], h['p_true'], h['p_qd']
bias = pt - po
bm = np.array([np.median(bias[a:b]) for a, b in zip(st, en)]); bp = np.array([np.ptp(bias[a:b]) for a, b in zip(st, en)])
print(f'waist-pitch action [{pa.min():+.4f},{pa.max():+.4f}] (bound +-{BND}); |a|>bound+1e-4: {int((np.abs(pa) > BND + 1e-4).sum())}; rows at -bound (a <= -0.98 b): {100*(pa <= -0.98*BND).mean():.2f}%')
print(f'bias-free waist pitch [{pt.min():+.3f},{pt.max():+.3f}] (stop +-{STOP}); > stop+0.02: {100*(pt > STOP + 0.02).mean():.3f}%')
print(f'per-episode bias fit (median q_true - obs): |b| p50 {np.median(np.abs(bm)):.4f}, max {np.abs(bm).max():.4f} (cfg +-0.025); within-episode ptp p50 {np.median(bp):.2e} p99 {np.percentile(bp, 99):.2e} max {bp.max():.2e}')
ra, ro, rt, rqd = h['r_a'], h['r_obs'], h['r_true'], h['r_qd']
biasr = rt - ro; bmr = np.array([np.median(biasr[a:b]) for a, b in zip(st, en)]); bpr = np.array([np.ptp(biasr[a:b]) for a, b in zip(st, en)])
print(f'waist-roll: action [{ra.min():+.3f},{ra.max():+.3f}] (scaling 0.488); per-episode bias |b| max {np.abs(bmr).max():.4f}, ptp p99 {np.percentile(bpr, 99):.2e}')
tau = KP * (pa - po) - KD * pqd
taur = KP * (ra - ro) - KD * rqd
for lab, m0 in [('B rows [6000,9399], episode started >= 30 frames earlier', (gs >= 6000) & (gs <= 9399) & (smts <= mts - 30)),
                ('late 40% rows (gs >= q60), started >= 30 frames earlier', (gs >= np.quantile(gs, 0.6)) & (smts <= mts - 30))]:
    print(f'-- {lab}: waist pitch (q true; tau = 40(a - obs) - 5 qd, first substep; ceiling = 40(0.64 + obs))')
    for k, (lo, hi) in W.items():
        m = m0 & (clip >= lo) & (clip < hi)
        print(f"   {k:6s} n {int(m.sum()):6d} | tgt at -bound {100*(pa[m] <= -0.98*BND).mean():5.1f}% | q>0.9 stop {100*(pt[m] > 0.9*STOP).mean():5.1f}% | q p50 {np.median(pt[m]):+.3f} | "
              f"tau p50 {np.median(tau[m]):+5.1f} p5 {np.percentile(tau[m], 5):+5.1f} | |tau|>=48 {100*(np.abs(tau[m]) >= EFF).mean():4.1f}% | ceil p50 {np.median(KP*(BND + po[m])):4.1f} | roll |tau| p95 {np.percentile(np.abs(taur[m]), 95):4.1f}")
dn = s['dones'].astype(bool); er = s['next_err_root_pos']; rn = h['refn']; e = np.abs(rn - er)
bt = s['next_done_bad_tracking'].astype(bool)
print(f'non-done rows: max | ||ref_pos_b(next)|| - next_err_root_pos | = {e[~dn].max():.2e}; done rows p50 {np.median(e[dn]):.3f} -> post-reset on done rows. '
      f'bad-tracking rows: ||ref_pos_b(next)||>0.5 {100*(rn[bt] > 0.5).mean():.1f}% vs next_err_root_pos>0.5 {100*(er[bt] > 0.5).mean():.1f}%')
rw = s['rewards']
print(f'rewards [{rw.min():.3f},{rw.max():.3f}], rows < -0.3: {int((rw < -0.3).sum())} ({100*(rw < -0.3).mean():.3f}%); B rows < -0.3: {100*(rw[(gs>=6000)&(gs<=9399)] < -0.3).mean():.3f}%')
for k in range(10):
    m = (gs >= 1000 * k) & (gs < 1000 * (k + 1))
    print(f'   gs {1000*k:5d}: reward<-0.3 rows {100*(rw[m] < -0.3).mean():.3f}%  (<-0.15 {100*(rw[m] < -0.15).mean():.2f}%)')
