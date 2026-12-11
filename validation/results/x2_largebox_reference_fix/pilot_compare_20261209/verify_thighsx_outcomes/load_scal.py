"""Load the 1-D columns of each dataset into a cache npz (own code)."""
import sys, time, numpy as np, h5py
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
R = '/home/cai/holosoma/offline_data/'
D = {'THX': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5',
     'CAP': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5',
     'W48': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5',
     'G1': 'g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5'}
for tag in sys.argv[1:]:
    t0 = time.time()
    with h5py.File(R + D[tag], 'r') as f:
        keys = [k for k in f.keys() if f[k].ndim == 1]
        np.savez(OUT + f'scal_{tag}.npz', **{k: f[k][:] for k in keys})
        print(tag, f['actions'].shape, sorted(keys), dict(f.attrs), f'{time.time()-t0:.0f}s', flush=True)
