"""Where are the |dof_vel| spikes (>40 rad/s) in GM/BASE/W48: joints, steps-to-episode-end, termination type, gs."""
import numpy as np, h5py
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
R = '/home/cai/holosoma/offline_data/'
D = {'GM': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_dataset.h5',
     'BASE': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5',
     'W48': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5'}
for tag, p in D.items():
    h = np.load(C + f'health_{tag}.npz'); s = dict(np.load(C + f'scal_{tag}.npz'))
    dv = h['dv_absmax']; N = len(dv)
    eid = s['episode_id']; cut = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, cut]; en = np.r_[cut, N]; L = en - st
    rowep = np.repeat(np.arange(len(st)), L); toend = en[rowep] - 1 - np.arange(N)
    bt = s['next_done_bad_tracking'].astype(bool)[en - 1][rowep]
    for thr in (20, 30, 40):
        m = dv > thr; print(f'{tag}: rows |qd|>{thr}: {m.sum()} ({1e4*m.mean():.2f} per 10k); in eps ending bad-tracking {100*bt[m].mean():.0f}%; within 10 steps of end {100*(toend[m] <= 10).mean():.0f}%; gs>=6000 {100*(s["next_global_step"][m] >= 6000).mean():.0f}%')
    idx = np.flatnonzero(dv > 40)
    if len(idx):
        with h5py.File(R + p, 'r') as f:
            q = f['critic_observations'][idx.tolist(), 64:93]
        j = np.abs(q).argmax(1)
        print(f'   >40 rows by joint: {dict(zip(*[x.tolist() for x in np.unique(j, return_counts=True)]))}; clip frames {np.percentile(s["motion_time_step"][idx] - 100, [10, 50, 90]).tolist()}; steps to end p50 {np.median(toend[idx])}')
