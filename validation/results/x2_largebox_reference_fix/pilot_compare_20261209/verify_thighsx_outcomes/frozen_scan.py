"""Look for PhysX-failure signatures: frozen transitions, all-zero joint velocities, error columns over time."""
import sys, numpy as np, h5py
R = '/home/cai/holosoma/offline_data/'
D = {'THX': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5', 'CAP': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5'}
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
tag = sys.argv[1]
with h5py.File(R + D[tag], 'r') as f:
    N = f['actions'].shape[0]; CH = 1 << 17
    frozen = np.zeros(N, bool); dvzero = np.zeros(N, bool); dpos = np.zeros(N, np.float32)
    for s0 in range(0, N, CH):
        s1 = min(s0 + CH, N)
        c = f['critic_observations'][s0:s1]; cn = f['next_critic_observations'][s0:s1]
        frozen[s0:s1] = np.abs(cn[:, 35:93] - c[:, 35:93]).max(1) == 0
        dvzero[s0:s1] = np.abs(c[:, 64:93]).max(1) == 0
        dpos[s0:s1] = np.abs(cn[:, 35:64] - c[:, 35:64]).max(1)
s = dict(np.load(C + f'scal_{tag}.npz'))
gs = s['next_global_step']
print(f'{tag}: rows with identical joint pos+vel in next state: {frozen.sum()} | rows with all-zero joint vel: {dvzero.sum()} | max per-step joint jump {dpos.max():.3f} rad (p99.99 {np.percentile(dpos, 99.99):.3f})')
for k in ['next_err_object_pos', 'next_err_object_ori', 'next_err_root_pos', 'next_err_body_pos_max']:
    x = s[k]; dn = s['dones'].astype(bool)
    print(f'  {k:22s} (non-done rows) p50 {np.median(x[~dn]):.4f} p99 {np.percentile(x[~dn], 99):.4f} max {x[~dn].max():.3f}; by 1000-step decile p50: ' + ' '.join(f'{np.median(x[~dn & (gs // 1000 == k)]):.3f}' for k in range(10)))
# per-100-step bad-tracking share of rows (any sudden jump?)
bt = s['next_done_bad_tracking'].astype(bool)
r = np.array([bt[gs // 100 == k].mean() * 100 for k in range(100)])
print('  bad-tracking per 100 rows by 100-step bin, 50..99:', ' '.join(f'{x:.2f}' for x in r[50:]))
print('  max ratio of consecutive bins (50..99):', np.max(r[51:] / r[50:-1]).round(2), 'rows per 100-step bin min/max', min((gs // 100 == k).sum() for k in range(1, 100)), max((gs // 100 == k).sum() for k in range(1, 100)))
