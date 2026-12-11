import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
LIM = {'x2': (0.314, 13, 0.886), 'g1': (0.52, 14, None)}
for tag, rb in [('W48', 'x2'), ('CAP', 'x2'), ('G1', 'g1'), ('BASE', 'x2')]:
    h = dict(np.load(C + f'health_{tag}.npz')); s = dict(np.load(C + f'scal_{tag}.npz'))
    N = len(h['q_absmax']); gs = s['next_global_step']; dn = s['dones'].astype(bool)
    print(f'===== {tag} rows {N}')
    print('  non-finite element counts:', dict(zip(h['nonfin_names'].tolist(), h['nonfin'].tolist())))
    for a in ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']:
        rm = h[f'rowmax_{a}']
        print(f'  {a:26s} row max|x|: p50 {np.median(rm):7.2f} p99.9 {np.percentile(rm, 99.9):8.2f} p99.999 {np.percentile(rm, 99.999):9.2f} max {rm.max():10.2f} | rows >100: {(rm>100).sum()}, >1e3: {(rm>1e3).sum()}')
    for nm in ['q_absmax', 'qn_absmax', 'dv_absmax', 'bp_absmax']:
        x = h[nm]; print(f'  {nm:10s} p50 {np.median(x):6.2f} p99.99 {np.percentile(x, 99.99):7.2f} max {x.max():8.2f}' + (f' | rows |dof_pos|>20: {(x>20).sum()}, >4: {(x>4).sum()}' if nm[0] == 'q' else '') + (f' | rows |dof_vel|>50: {(x>50).sum()}, >100: {(x>100).sum()}' if nm == 'dv_absmax' else '') + (f' | rows |body pos|>2 m: {(x>2).sum()}' if nm == 'bp_absmax' else ''))
    # which critic columns have the largest max
    cm = np.maximum(np.abs(h['colmin_critic_observations']), np.abs(h['colmax_critic_observations']))
    top = np.argsort(cm)[::-1][:6]
    print('  critic columns with largest |max|:', [(int(i), round(float(cm[i]), 1)) for i in top])
    am = np.maximum(np.abs(h['colmin_actions']), np.abs(h['colmax_actions']))
    print('  |action| max per joint:', np.round(am, 3).tolist())
    lim, wi, ab = LIM[rb]
    wq, wa = h['wp_q'], h['wp_a']
    print(f'  waist pitch q range [{wq.min():.3f}, {wq.max():.3f}] (stop +-{lim}); |q|>stop+0.02: {(np.abs(wq)>lim+0.02).mean()*100:.3f}% ; waist pitch action range [{wa.min():.3f},{wa.max():.3f}]' + (f' (bound {ab})' if ab else ''))
    late = (gs >= 6000) & (gs <= 9399)
    print(f'  late rows: waist pitch q > 0.9*stop: {(wq[late] > 0.9*lim).mean()*100:.2f}%, action > stop: {(wa[late] > lim).mean()*100:.2f}%, action > 0.8 rad: {(wa[late] > 0.8).mean()*100:.2f}%')
    cc, co = h['cont_crit'], h['cont_obs']
    ok = np.isfinite(cc)
    print(f'  continuity next_critic[i] vs critic[i+1] (same episode, {ok.sum()} pairs): max {np.nanmax(cc):.3g}, rows >1e-5: {(cc[ok]>1e-5).sum()} | obs: max {np.nanmax(co):.3g}, rows >1e-5: {(co[np.isfinite(co)]>1e-5).sum()}')
    r = s['rewards']; print(f'  rewards: min {r.min():.3f} max {r.max():.3f} p0.01 {np.percentile(r,0.01):.3f}; next_err_* max: ' + ', '.join(f'{k}' for k in []))
