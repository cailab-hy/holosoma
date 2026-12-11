import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
SC = ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'mc_return', 'episode_return']
SCALE_GM = np.array([2.8680, 2.9060, 3.4300, 1.7383, 0.8160, 0.2620, 2.8680, 2.9060, 3.4300, 1.7383, 0.8160, 0.2625, 3.4300, 0.6400, 0.4880, 3.2800, 2.7930,
                     2.5560, 2.0556, 2.5560, 0.5580, 1.5710, 3.2800, 2.7930, 2.5560, 2.0556, 2.5560, 0.5580, 1.5710])  # FastSAC scaling, GM log
CFG = {'GM': (0.64, 48.0), 'W48': (0.886, 48.0), 'BASE': (0.314, 24.0)}
W = {'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'hold2': (255, 285), 'rise2': (285, 325)}
for tag in ['GM', 'W48', 'BASE']:
    h = dict(np.load(C + f'health_{tag}.npz')); s = dict(np.load(C + f'scal_{tag}.npz'))
    N = len(h['wp_a']); gs = s['next_global_step']; mts = s['motion_time_step'].astype(np.int64); clip = mts - 100
    eid = s['episode_id']; cut = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, cut]; en = np.r_[cut, N]; L = en - st; la = en - 1
    rowep = np.repeat(np.arange(len(st)), L); smts = s['motion_time_step'][st][rowep]
    bnd, eff = CFG[tag]
    print(f'===== {tag} rows {N} (bound {bnd}, effort {eff})')
    print('  non-finite: ' + ', '.join(f"{k} {int(h['nonfin_' + k])}" for k in ARR + SC))
    for a in ARR:
        rm = h['rmax_' + a]; print(f'  {a:25s} row max|x| p50 {np.median(rm):6.2f} p99.9 {np.percentile(rm, 99.9):6.2f} max {rm.max():6.2f}')
    print(f"  |dof_pos-default| max {h['q_absmax'].max():.2f}, |dof_vel| max {h['dv_absmax'].max():.1f} (p99.99 {np.percentile(h['dv_absmax'], 99.99):.1f}), |action| max {h['act_absmax'].max():.2f}")
    am = np.maximum(np.abs(h['cmin_actions']), np.abs(h['cmax_actions']))
    if tag == 'GM':
        r = am / SCALE_GM
        print(f'  per-joint |action| max / FastSAC scaling: max {r.max():.4f} (joint {r.argmax()}), joints at >=0.999 of bound: {np.flatnonzero(r >= 0.999).tolist()}')
    cc, co = h['cont_c'], h['cont_o']
    print(f"  continuity within episode: next_critic[i] vs critic[i+1] max {np.nanmax(cc):.2g} | next_obs vs obs max {np.nanmax(co):.2g} | pairs {int(np.isfinite(cc).sum())}")
    print(f"  torso_link 6D in anchor frame vs I: max {np.nanmax(h['torso_I_err']):.2e} (anchor = torso_link)")
    # waist pitch: action/bound, bias-free q vs obs, bias per episode
    wa, wr, wt, wqd = h['wp_a'], h['wp_rel'], h['wp_true'], h['wp_qd']
    bias = wt - wr  # = default(0) + per-env bias
    bm = np.array([np.median(bias[a:b]) for a, b in zip(st, en)]); bsd = np.array([np.ptp(bias[a:b]) for a, b in zip(st, en)])
    print(f'  waist-pitch action range [{wa.min():+.4f},{wa.max():+.4f}] (bound +-{bnd}); |a|>bound+1e-4 rows {int((np.abs(wa) > bnd + 1e-4).sum())}')
    print(f'  bias-free waist pitch (pelvis-in-torso) range [{wt.min():+.3f},{wt.max():+.3f}] (stop +-0.314) | >0.314+0.02: {100*(wt > 0.334).mean():.3f}% rows')
    print(f'  recovered per-episode bias (q_true - obs): |median| p50 {np.median(np.abs(bm)):.4f} max {np.abs(bm).max():.4f} (cfg +-0.025) | within-episode ptp p50 {np.median(bsd):.4f} p99 {np.percentile(bsd, 99):.4f}')
    late = (gs >= 6000) & (gs <= 9399) & (smts <= mts - 30)
    tau = 40 * (wa - wr) - 5 * wqd  # first-substep PD torque (bias cancels)
    out = []
    for k, (lo, hi) in W.items():
        m = late & (clip >= lo) & (clip < hi)
        out.append(f"{k}: tgt at bound {100*(wa[m] <= -0.98*bnd).mean():4.1f}%, q>0.9stop {100*(wt[m] > 0.2826).mean():4.1f}%, tau p50 {np.median(tau[m]):+5.1f} p5 {np.percentile(tau[m], 5):+5.1f}, |tau|>=eff {100*(np.abs(tau[m]) >= eff).mean():4.1f}%, ceil p50 {np.median(40*(bnd + wr[m])):4.1f}")
    print('  late [6000,9399] arrived rows (waist pitch, q true; tau = 40(a-q_rel)-5qd):\n    ' + '\n    '.join(out))
    # terminal rows: next_err_root_pos vs ||motion_ref_pos_b|| of next_critic (pre-reset)
    dn = s['dones'].astype(bool); er = s['next_err_root_pos']; an = h['refposn_norm']; e = np.abs(an - er)
    bt = s['next_done_bad_tracking'].astype(bool)
    print(f'  non-done rows | ||ref_pos_b(next)|| - next_err_root_pos | max {e[~dn].max():.2e}; done rows p50 {np.median(e[dn]):.3f} -> next_err_* post-reset on done rows: '
          f'bad-tracking rows with ||ref_pos_b||>0.5: {100*(an[bt] > 0.5).mean():.1f}% vs next_err_root_pos>0.5: {100*(er[bt] > 0.5).mean():.1f}%')
    me = s['next_done_motion_ends'].astype(bool); to = s['next_done_timeout'].astype(bool)
    multi = la[(bt.astype(int) + me + to)[la] > 1]
    print(f'  last rows with >1 flag: {len(multi)} -> bt&me {int((bt & me)[multi].sum())}, bt&to {int((bt & to)[multi].sum())}, me&to {int((me & to)[multi].sum())}')
    r = s['rewards']; print(f'  rewards [{r.min():.3f},{r.max():.3f}]; undesired-contact-scale negatives: rows with reward < -0.3: {int((r < -0.3).sum())}')
