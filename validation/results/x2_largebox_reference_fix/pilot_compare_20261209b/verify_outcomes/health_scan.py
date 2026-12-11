"""Own chunked health scan of one collection (hssim python, h5py).
Per row: non-finite flags, row |x| max, joint ranges, continuity (next_*[i] vs *[i+1] within episode), waist pitch
obs/action, bias-free waist pitch from pelvis-in-torso orientation (robot_body_ori_b body 0), estimated first-substep
waist-pitch PD torque kp*(a - q_rel) - kd*qd (per-env bias cancels: q_rel = q - default - bias), terminal checks."""
import sys, time, numpy as np, h5py
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
R = '/home/cai/holosoma/offline_data/'
D = {'GM': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_dataset.h5',
     'BASE': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5',
     'W48': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5',
     'G1': 'g1_29dof_wbt_fastsac_episode1m_env256_dataset.h5',
     'CAP': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5',
     'THX': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_thighsx_dataset.h5'}
tag = sys.argv[1]
WP = 14 if tag == 'G1' else 13  # X2: idx13 waist pitch (FastSAC scaling 0.64 at idx13 in the GM log); G1: idx14
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
CH = 1 << 17


def six(x):
    m = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    c1 = m[..., 0] / np.linalg.norm(m[..., 0], axis=-1, keepdims=True)
    c2 = m[..., 1] - (c1 * m[..., 1]).sum(-1, keepdims=True) * c1
    c2 /= np.linalg.norm(c2, axis=-1, keepdims=True)
    return np.stack([c1, c2, np.cross(c1, c2)], -1)


t0 = time.time()
with h5py.File(R + D[tag], 'r') as f:
    N = f['actions'].shape[0]
    eid = f['episode_id'][:]
    same_next = np.r_[eid[1:] == eid[:-1], False]
    o = {}
    for a in ARR:
        o[f'nonfin_{a}'] = 0
        o[f'cmin_{a}'] = np.full(f[a].shape[1], np.inf, np.float32); o[f'cmax_{a}'] = np.full(f[a].shape[1], -np.inf, np.float32)
        o[f'rmax_{a}'] = np.zeros(N, np.float32)
    per = ['cont_c', 'cont_o', 'wp_rel', 'wp_reln', 'wp_a', 'wp_qd', 'wp_true', 'wp_truen', 'wp_ref', 'torso_I_err', 'dv_absmax', 'q_absmax',
           'refposn_norm', 'act_absmax']
    for k in per: o[k] = np.full(N, np.nan, np.float32)
    for s0 in range(0, N, CH):
        s1 = min(s0 + CH, N); e1 = min(s1 + 1, N); n = s1 - s0
        blk = {a: f[a][s0:e1] for a in ARR}
        for a in ARR:
            x = blk[a][:n]; fin = np.isfinite(x); o[f'nonfin_{a}'] += int((~fin).sum()); xz = np.where(fin, x, 0)
            o[f'cmin_{a}'] = np.minimum(o[f'cmin_{a}'], xz.min(0)); o[f'cmax_{a}'] = np.maximum(o[f'cmax_{a}'], xz.max(0))
            o[f'rmax_{a}'][s0:s1] = np.abs(xz).max(1)
        c = blk['critic_observations'][:n]; cn = blk['next_critic_observations'][:n]; a = blk['actions'][:n]
        o['wp_rel'][s0:s1] = c[:, 35 + WP]; o['wp_reln'][s0:s1] = cn[:, 35 + WP]; o['wp_a'][s0:s1] = a[:, WP]
        o['wp_qd'][s0:s1] = c[:, 64 + WP]; o['wp_ref'][s0:s1] = c[:, 93 + WP]
        o['dv_absmax'][s0:s1] = np.abs(c[:, 64:93]).max(1); o['q_absmax'][s0:s1] = np.abs(c[:, 35:64]).max(1)
        o['act_absmax'][s0:s1] = np.abs(a).max(1)
        o['refposn_norm'][s0:s1] = np.linalg.norm(cn[:, 157:160], axis=1)
        for cc, key in [(c, 'wp_true'), (cn, 'wp_truen')]:
            B = six(cc[:, 160:166])  # pelvis orientation in torso (anchor) frame
            Rm = np.swapaxes(B, -1, -2)  # torso in pelvis = Rz(yaw) Ry(pitch) Rx(roll) [X2]; G1: Rz Rx Ry
            if tag == 'G1':
                o[key][s0:s1] = np.arctan2(Rm[:, 0, 2], Rm[:, 2, 2])  # Rz Rx Ry: R02 = cx sy, R22 = cx cy
            else:
                o[key][s0:s1] = -np.arcsin(np.clip(Rm[:, 2, 0], -1, 1))
        T = six(c[:, 160 + 7 * 6:160 + 8 * 6]); o['torso_I_err'][s0:s1] = np.abs(T - np.eye(3)).max((1, 2))
        for cur, nxt, key in [('critic_observations', 'next_critic_observations', 'cont_c'), ('observations', 'next_observations', 'cont_o')]:
            fol = blk[cur][1:]
            if fol.shape[0] < n: fol = np.concatenate([fol, np.full((1, fol.shape[1]), np.nan, np.float32)], 0)
            d = np.abs(blk[nxt][:n] - fol[:n]).max(1)
            o[key][s0:s1] = np.where(same_next[s0:s1], d, np.nan)
        if (s0 // CH) % 5 == 0: print(f'{tag} {s1}/{N} {time.time()-t0:.0f}s', flush=True)
    for k in ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'mc_return', 'episode_return']:
        o[f'nonfin_{k}'] = int((~np.isfinite(f[k][:])).sum())
np.savez(OUT + f'health_{tag}.npz', **o)
print(tag, 'done', f'{time.time()-t0:.0f}s')
