"""Own chunked health scan: non-finite, |dof_pos|, dof_vel, body pos, per-column ranges, continuity, waist pitch."""
import sys, time, numpy as np, h5py
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
R = '/home/cai/holosoma/offline_data/'
D = {'THX': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5',
     'CAP': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5',
     'W48': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5',
     'G1': 'g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5'}
X2DEF = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0, 0.2, 0.2, 0, -0.3, 0, 0, 0, 0.2, -0.2, 0, -0.3, 0, 0, 0], np.float32)
G1DEF = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0, 0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], np.float32)
tag = sys.argv[1]
DEF, WP = (G1DEF, 14) if tag == 'G1' else (X2DEF, 13)
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
CH = 1 << 17
t0 = time.time()
with h5py.File(R + D[tag], 'r') as f:
    N = f['actions'].shape[0]
    eid = f['episode_id'][:]
    same_next = np.r_[eid[1:] == eid[:-1], False]
    out = {}
    for a in ARR:
        out[f'nonfin_{a}'] = 0; out[f'nonfinrows_{a}'] = np.zeros(N, bool)
        out[f'cmin_{a}'] = np.full(f[a].shape[1], np.inf, np.float32); out[f'cmax_{a}'] = np.full(f[a].shape[1], -np.inf, np.float32)
        out[f'rmax_{a}'] = np.zeros(N, np.float32)
    for k in ['q_absmax', 'qn_absmax', 'dv_absmax', 'dvn_absmax', 'bp_absmax', 'wp_q', 'wp_a', 'wp_qn', 'cont_c', 'cont_o', 'act_absmax']:
        out[k] = np.full(N, np.nan, np.float32)
    for s0 in range(0, N, CH):
        s1 = min(s0 + CH, N); e1 = min(s1 + 1, N)
        blk = {a: f[a][s0:e1] for a in ARR}  # one extra row of look-ahead when available
        n = s1 - s0
        for a in ARR:
            x = blk[a][:n]; fin = np.isfinite(x)
            out[f'nonfin_{a}'] += int((~fin).sum()); out[f'nonfinrows_{a}'][s0:s1] = ~fin.all(1)
            xz = np.where(fin, x, 0)
            out[f'cmin_{a}'] = np.minimum(out[f'cmin_{a}'], xz.min(0)); out[f'cmax_{a}'] = np.maximum(out[f'cmax_{a}'], xz.max(0))
            out[f'rmax_{a}'][s0:s1] = np.abs(xz).max(1)
        c = blk['critic_observations'][:n]; cn = blk['next_critic_observations'][:n]
        q = c[:, 35:64] + DEF; qn = cn[:, 35:64] + DEF
        out['q_absmax'][s0:s1] = np.abs(q).max(1); out['qn_absmax'][s0:s1] = np.abs(qn).max(1)
        out['dv_absmax'][s0:s1] = np.abs(c[:, 64:93]).max(1); out['dvn_absmax'][s0:s1] = np.abs(cn[:, 64:93]).max(1)
        out['bp_absmax'][s0:s1] = np.abs(c[:, 244:286]).max(1)
        out['wp_q'][s0:s1] = q[:, WP]; out['wp_qn'][s0:s1] = qn[:, WP]; out['wp_a'][s0:s1] = blk['actions'][:n, WP]
        out['act_absmax'][s0:s1] = np.abs(blk['actions'][:n]).max(1)
        for cur, nxt, key in [('critic_observations', 'next_critic_observations', 'cont_c'), ('observations', 'next_observations', 'cont_o')]:
            fol = blk[cur][1:]
            if fol.shape[0] < n: fol = np.concatenate([fol, np.full((1, fol.shape[1]), np.nan, np.float32)], 0)
            d = np.abs(blk[nxt][:n] - fol[:n]).max(1)
            out[key][s0:s1] = np.where(same_next[s0:s1], d, np.nan)
        print(f'{tag} {s1}/{N} {time.time()-t0:.0f}s', flush=True)
    for k in ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'next_err_object_pos', 'next_err_object_ori', 'mc_return', 'episode_return']:
        x = f[k][:]; out[f'nonfin_{k}'] = int((~np.isfinite(x)).sum())
np.savez(OUT + f'health_{tag}.npz', **out)
print(tag, 'done', f'{time.time()-t0:.0f}s')
