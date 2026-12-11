"""Chunked full scan of one dataset: non-finite counts, per-column min/max, per-row max-abs summaries,
continuity next_*[i] vs *[i+1] inside episodes. Writes cache/health_<TAG>.npz"""
import sys, time
import numpy as np, h5py
TAG, PATH, ROBOT = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
if ROBOT == 'x2':
    DEF = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, -0.3, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, -0.3, 0.0, 0.0, 0.0], np.float32)
    WP = 13
else:
    DEF = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0], np.float32)
    WP = 14
ARR = ['actions', 'observations', 'next_observations', 'critic_observations', 'next_critic_observations']
SCAL = ['rewards', 'next_err_root_pos', 'next_err_root_ori', 'next_err_body_pos_max', 'next_err_body_pos_mean']
CH = 128 * 1024
t0 = time.time()
with h5py.File(PATH, 'r') as f:
    N = f['actions'].shape[0]
    eid = f['episode_id'][:]
    dones = f['dones'][:].astype(bool)
    same_next = np.r_[eid[1:] == eid[:-1], False]  # row i+1 belongs to same episode
    colmin = {a: np.full(f[a].shape[1], np.inf) for a in ARR}
    colmax = {a: np.full(f[a].shape[1], -np.inf) for a in ARR}
    nonfin = {a: 0 for a in ARR + SCAL}
    nonfin_rows = {a: np.zeros(N, bool) for a in ARR + SCAL}
    rowmax = {a: np.zeros(N, np.float32) for a in ARR}
    q_absmax = np.zeros(N, np.float32); qn_absmax = np.zeros(N, np.float32)
    dv_absmax = np.zeros(N, np.float32); bp_absmax = np.zeros(N, np.float32)
    wp_q = np.zeros(N, np.float32); wp_a = np.zeros(N, np.float32)
    cont_crit = np.full(N, np.nan, np.float32); cont_obs = np.full(N, np.nan, np.float32)
    prev_last = {}
    for s0 in range(0, N, CH):
        s1 = min(s0 + CH, N)
        blk = {a: f[a][s0:s1] for a in ARR}
        # one row of lookahead for continuity
        la = {a: (f[a][s1:s1 + 1] if s1 < N else None) for a in ['observations', 'critic_observations']}
        for a in ARR:
            x = blk[a]
            fin = np.isfinite(x)
            nonfin[a] += int((~fin).sum())
            nonfin_rows[a][s0:s1] = ~fin.all(1)
            xm = np.where(fin, x, 0)
            colmin[a] = np.minimum(colmin[a], xm.min(0)); colmax[a] = np.maximum(colmax[a], xm.max(0))
            rowmax[a][s0:s1] = np.abs(xm).max(1)
        c = blk['critic_observations']; cn = blk['next_critic_observations']
        q = c[:, 35:64] + DEF
        q_absmax[s0:s1] = np.abs(q).max(1)
        qn_absmax[s0:s1] = np.abs(cn[:, 35:64] + DEF).max(1)
        dv_absmax[s0:s1] = np.abs(c[:, 64:93]).max(1)
        bp_absmax[s0:s1] = np.abs(c[:, 244:286]).max(1)
        wp_q[s0:s1] = q[:, WP]
        wp_a[s0:s1] = blk['actions'][:, WP]
        for cur, nxt, dst in [('critic_observations', 'next_critic_observations', cont_crit), ('observations', 'next_observations', cont_obs)]:
            follow = blk[cur][1:]
            if la[cur] is not None:
                follow = np.concatenate([follow, la[cur]], 0)
            else:
                follow = np.concatenate([follow, np.full((1, follow.shape[1]), np.nan, np.float32)], 0)
            diff = np.abs(blk[nxt] - follow).max(1)
            m = same_next[s0:s1]
            dst[s0:s1] = np.where(m, diff, np.nan)
        print(f'{TAG} {s1}/{N} {time.time()-t0:.0f}s', flush=True)
    for a in SCAL:
        x = f[a][:]
        nonfin[a] = int((~np.isfinite(x)).sum()); nonfin_rows[a] = ~np.isfinite(x)
np.savez(OUT + f'health_{TAG}.npz', **{f'colmin_{a}': colmin[a] for a in ARR}, **{f'colmax_{a}': colmax[a] for a in ARR},
         **{f'rowmax_{a}': rowmax[a] for a in ARR}, **{f'nonfinrows_{a}': nonfin_rows[a] for a in ARR + SCAL},
         nonfin=np.array([nonfin[a] for a in ARR + SCAL]), nonfin_names=np.array(ARR + SCAL),
         q_absmax=q_absmax, qn_absmax=qn_absmax, dv_absmax=dv_absmax, bp_absmax=bp_absmax, wp_q=wp_q, wp_a=wp_a,
         cont_crit=cont_crit, cont_obs=cont_obs)
print(TAG, 'done', time.time() - t0)
