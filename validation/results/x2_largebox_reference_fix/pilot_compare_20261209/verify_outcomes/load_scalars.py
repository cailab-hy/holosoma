import sys, numpy as np, h5py
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
D = {'W48': 'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5',
     'CAP': 'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5',
     'G1': 'offline_data/g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5',
     'BASE': 'offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5'}
K = ['episode_id', 'motion_time_step', 'next_global_step', 'dones', 'truncations', 'next_done_bad_tracking',
     'next_done_motion_ends', 'next_done_timeout', 'next_done_segment_ends', 'rewards', 'next_episode_step',
     'episode_length', 'episode_data_complete', 'episode_return', 'd3_segment_id', 'motion_phase']
for tag in sys.argv[1:]:
    with h5py.File('/home/cai/holosoma/' + D[tag], 'r') as f:
        np.savez(OUT + f'scal_{tag}.npz', **{k: f[k][:] for k in K})
    print(tag, 'ok', flush=True)
