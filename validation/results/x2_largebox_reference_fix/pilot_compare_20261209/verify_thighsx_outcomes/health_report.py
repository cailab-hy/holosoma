import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
SC = ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'next_err_object_pos', 'next_err_object_ori', 'mc_return', 'episode_return']
OFF = 100
for tag in ['THX', 'CAP', 'W48', 'G1']:
    h = dict(np.load(C + f'health_{tag}.npz')); s = dict(np.load(C + f'scal_{tag}.npz'))
    N = len(h['q_absmax']); gs = s['next_global_step']; mts = s['motion_time_step']; clip = mts - OFF
    lim, ab = (0.52, None) if tag == 'G1' else (0.314, 0.314 if tag in ('THX', 'CAP') else 0.886)
    print(f'===== {tag} rows {N}')
    print('  non-finite elements: ' + ', '.join(f"{a} {int(h['nonfin_' + a])}" for a in ARR + SC))
    for a in ARR:
        rm = h['rmax_' + a]
        print(f'  {a:25s} row max|x| p50 {np.median(rm):6.2f} p99.9 {np.percentile(rm, 99.9):6.2f} max {rm.max():7.2f} | rows >50 {(rm > 50).sum()} >100 {(rm > 100).sum()}')
    for k, thr in [('q_absmax', (4, 20)), ('qn_absmax', (4, 20)), ('dv_absmax', (50, 100)), ('dvn_absmax', (50, 100)), ('bp_absmax', (2, 5)), ('act_absmax', (3, 5))]:
        x = h[k]; print(f'  {k:10s} p50 {np.median(x):6.2f} p99.99 {np.percentile(x, 99.99):6.2f} max {x.max():7.2f} | rows > {thr[0]}: {(x > thr[0]).sum()}, > {thr[1]}: {(x > thr[1]).sum()}')
    am = np.maximum(np.abs(h['cmin_actions']), np.abs(h['cmax_actions']))
    print('  |action| max per joint:', np.round(am, 2).tolist())
    cc, co = h['cont_c'], h['cont_o']; ok = np.isfinite(cc)
    print(f'  continuity next_*[i] == *[i+1] within episode ({ok.sum()} pairs): critic max {np.nanmax(cc):.2g}, obs max {np.nanmax(co):.2g}')
    wq, wa, wqn = h['wp_q'], h['wp_a'], h['wp_qn']
    late = (gs >= 6000) & (gs <= 9399)
    print(f'  waist pitch q range [{wq.min():.3f},{wq.max():.3f}] (limit +-{lim}); action range [{wa.min():.3f},{wa.max():.3f}]' + (f' (FastSAC bound {ab})' if ab else ''))
    segs = {'hold1': (30, 60), 'rise1': (60, 105), 'hold2': (255, 285), 'rise2': (285, 325)}
    print('  late [6000,9399] rows: waist pitch q > 0.9*limit: all ' + f'{100*(wq[late] > 0.9*lim).mean():.1f}% | ' + ' '.join(f"{k} {100*(wq[late & (clip>=a) & (clip<b)] > 0.9*lim).mean():.1f}%" for k, (a, b) in segs.items())
          + f' | |q|>limit+0.02: {100*(np.abs(wq[late]) > lim + 0.02).mean():.2f}%')
    r = s['rewards']; print(f'  rewards min {r.min():.3f} max {r.max():.3f}; next_err_root_pos max {s["next_err_root_pos"].max():.2f}, next_err_body_pos_max max {s["next_err_body_pos_max"].max():.2f}')
