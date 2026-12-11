"""Are next_err_* on done rows post-reset? Compare with |motion_ref_pos_b| from next_critic (final pre-reset obs)."""
import numpy as np, h5py
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
D = {'W48': 'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5',
     'CAP': 'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5'}
OFF = 100
SEGS = {'prepend': (-100, 0), 'desc1': (0, 30), 'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'desc2': (210, 255), 'hold2': (255, 285), 'rise2': (285, 325), 'append': (325, 425)}
for tag, p in D.items():
    s = dict(np.load(C + f'scal_{tag}.npz'))
    with h5py.File('/home/cai/holosoma/' + p, 'r') as f:
        m = f['next_critic_observations'][:, 157:160]; er = f['next_err_root_pos'][:]
    an = np.linalg.norm(m, axis=1)
    dn = s['dones'].astype(bool); bt = s['next_done_bad_tracking'].astype(bool)
    nd = ~dn
    e = np.abs(an - er)
    print(f'== {tag}: non-done rows |  ||motion_ref_pos_b|| - next_err_root_pos | p50 {np.median(e[nd]):.2e} p99 {np.percentile(e[nd],99):.2e} max {e[nd].max():.2e}')
    print(f'   bad-tracking rows: next_err_root_pos p50 {np.median(er[bt]):.3f}  vs  ||ref_pos_b|| (final obs) p50 {np.median(an[bt]):.3f}; fraction with ||ref_pos_b||>0.5: {(an[bt]>0.5).mean()*100:.1f}%  (next_err_root_pos>0.5: {(er[bt]>0.5).mean()*100:.1f}%)')
    late = (s['next_global_step'] >= 6000) & (s['next_global_step'] <= 9399)
    clip = s['motion_time_step'] - OFF
    o = []
    for k, (a, b) in SEGS.items():
        mm = late & bt & (clip >= a) & (clip < b)
        o.append(f'{k} {(an[mm]>0.5).mean()*100:4.0f}% (n={mm.sum()})')
    print('   late bad-tracking rows, share with anchor-position error > 0.5 m (pre-reset): ' + ', '.join(o))
