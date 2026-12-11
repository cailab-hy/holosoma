"""Own chunked health scan of the HP collection (hssim python, h5py), single process.
Per row: finite flags, row |x| max, per-column min/max, within-episode continuity (next_*[i] vs *[i+1]),
waist pitch/roll obs (dof_pos - default - bias), velocity, action, reference, bias-free waist pitch/roll from the pelvis
orientation in the torso (anchor) frame, torso 6D vs identity, ||motion_ref_pos_b|| of the next critic obs."""
import sys, time, numpy as np, h5py
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
import sys
D = {'HP': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_handw3.0_dataset.h5', 'GM': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_g1matched_fc_e48_b0.64_dataset.h5', 'W48': 'x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5'}
TAG = sys.argv[1]
P = '/home/cai/holosoma/offline_data/' + D[TAG]
WP, WR = 13, 14  # X2 dof order: waist_yaw 12, waist_pitch 13, waist_roll 14
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
CH = 1 << 17


def rot6(x):
    m = x.reshape(*x.shape[:-1], 3, 2).astype(np.float64)
    a = m[..., 0] / np.linalg.norm(m[..., 0], axis=-1, keepdims=True)
    b = m[..., 1] - (a * m[..., 1]).sum(-1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


t0 = time.time()
with h5py.File(P, 'r') as f:
    N = f['actions'].shape[0]
    eid = f['episode_id'][:]
    nxt_same = np.r_[eid[1:] == eid[:-1], False]
    o = {}
    for a in ARR:
        o['nf_' + a] = 0
        o['lo_' + a] = np.full(f[a].shape[1], np.inf, np.float32); o['hi_' + a] = np.full(f[a].shape[1], -np.inf, np.float32)
        o['rm_' + a] = np.zeros(N, np.float32)
    per = ['cc', 'co', 'p_obs', 'p_obsn', 'p_a', 'p_qd', 'p_ref', 'p_true', 'r_obs', 'r_a', 'r_qd', 'r_true', 'torsoI', 'qd_max', 'q_max', 'refn']
    for k in per: o[k] = np.full(N, np.nan, np.float32)
    for s0 in range(0, N, CH):
        s1 = min(s0 + CH, N); e1 = min(s1 + 1, N); n = s1 - s0
        B = {a: f[a][s0:e1] for a in ARR}
        for a in ARR:
            x = B[a][:n]; ok = np.isfinite(x); o['nf_' + a] += int((~ok).sum()); x = np.where(ok, x, 0)
            o['lo_' + a] = np.minimum(o['lo_' + a], x.min(0)); o['hi_' + a] = np.maximum(o['hi_' + a], x.max(0)); o['rm_' + a][s0:s1] = np.abs(x).max(1)
        c = B['critic_observations'][:n]; cn = B['next_critic_observations'][:n]; act = B['actions'][:n]
        o['p_obs'][s0:s1] = c[:, 35 + WP]; o['p_obsn'][s0:s1] = cn[:, 35 + WP]; o['p_a'][s0:s1] = act[:, WP]; o['p_qd'][s0:s1] = c[:, 64 + WP]
        o['p_ref'][s0:s1] = c[:, 93 + WP]
        o['r_obs'][s0:s1] = c[:, 35 + WR]; o['r_a'][s0:s1] = act[:, WR]; o['r_qd'][s0:s1] = c[:, 64 + WR]
        o['qd_max'][s0:s1] = np.abs(c[:, 64:93]).max(1); o['q_max'][s0:s1] = np.abs(c[:, 35:64]).max(1)
        o['refn'][s0:s1] = np.linalg.norm(cn[:, 157:160], axis=1)
        Rpt = rot6(c[:, 160:166])          # pelvis orientation expressed in the torso (anchor) frame
        Rtp = np.swapaxes(Rpt, -1, -2)     # torso in pelvis = Rz(yaw) Ry(pitch) Rx(roll)
        o['p_true'][s0:s1] = -np.arcsin(np.clip(Rtp[:, 2, 0], -1, 1))
        o['r_true'][s0:s1] = np.arctan2(Rtp[:, 2, 1], Rtp[:, 2, 2])
        T = rot6(c[:, 160 + 42:160 + 48]); o['torsoI'][s0:s1] = np.abs(T - np.eye(3)).max((1, 2))
        for cur, nx, key in [('critic_observations', 'next_critic_observations', 'cc'), ('observations', 'next_observations', 'co')]:
            fol = B[cur][1:]
            if fol.shape[0] < n: fol = np.concatenate([fol, np.full((1, fol.shape[1]), np.nan, np.float32)], 0)
            o[key][s0:s1] = np.where(nxt_same[s0:s1], np.abs(B[nx][:n] - fol[:n]).max(1), np.nan)
        print(f'{s1}/{N} {time.time()-t0:.0f}s', flush=True)
    for k in ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean', 'mc_return', 'episode_return']:
        o['nf_' + k] = int((~np.isfinite(f[k][:])).sum())
np.savez(OUT + f'health_{TAG}.npz', **o)
print('done', f'{time.time()-t0:.0f}s')
