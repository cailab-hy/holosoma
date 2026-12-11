import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
for tag in ['W48', 'CAP', 'G1', 'BASE']:
    d = dict(np.load(C + f'scal_{tag}.npz'))
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1
    st = np.r_[0, b]; en = np.r_[b, N]; L = en - st; last = en - 1
    print(f'===== {tag}: rows {N}, episodes {len(st)}, unique ids {len(np.unique(eid))}, id range {eid.min()}..{eid.max()}')
    print('  episode_length field == run length:', bool((d['episode_length'][st] == L).all()), ' complete flag all 1:', bool(d['episode_data_complete'].all()))
    dn = d['dones'].astype(bool); tr = d['truncations'].astype(bool); bt = d['next_done_bad_tracking'].astype(bool)
    me = d['next_done_motion_ends'].astype(bool); to = d['next_done_timeout'].astype(bool); se = d['next_done_segment_ends'].astype(bool)
    term = dn | tr
    print('  rows with done|trunc that are not the last row of an episode:', int(term[np.setdiff1d(np.arange(N), last)].sum()), '; last rows without done|trunc:', int((~term[last]).sum()))
    print(f'  done rows {dn.sum()}, trunc rows {tr.sum()}, timeout rows {to.sum()}, trunc==timeout {bool((tr==to).all())}, segment_ends {se.sum()}')
    print(f'  last-row flags: bt {bt[last].sum()}, me {me[last].sum()}, to {to[last].sum()}, bt&me {(bt&me)[last].sum()}, bt&to {(bt&to)[last].sum()}, me&to {(me&to)[last].sum()}, none {(~(bt|me|to))[last].sum()}')
    print(f'  dones on timeout rows: {dn[to].sum()}/{to.sum()}; bad/me on non-last rows: {bt[np.setdiff1d(np.arange(N), last)].sum()} / {me[np.setdiff1d(np.arange(N), last)].sum()}')
    mts = d['motion_time_step']
    print(f'  mts range {mts.min()}..{mts.max()}; last-row mts of motion-end eps: {np.unique(mts[last][me[last]], return_counts=True)}')
    # within-episode mts increments
    inc = np.diff(mts); same = eid[1:] == eid[:-1]
    u, c = np.unique(inc[same], return_counts=True)
    print('  within-episode mts increments:', dict(zip(u.tolist(), c.tolist())))
    z = same & (mts[:-1] == 0)
    print(f'  at mts==0 rows, P(stay at 0) = {(inc[z]==0).mean():.4f}')
    s0 = mts[st] == 0
    print(f'  start-at-0 fraction of episodes: {s0.mean():.4f}; start mts hist (100-bins):', np.histogram(mts[st], bins=[0,1,100,200,300,385,425,525])[0].tolist())
    ns = d['next_episode_step']
    print('  next_episode_step at first row:', np.unique(ns[st], return_counts=True)[0][:5], ' last row ns == L?', float((ns[last] == L).mean()), ' ns at last row for timeout eps', np.unique(ns[last][to[last]])[:5], ' L of timeout eps', np.unique(L[to[last]])[:10])
    if to[last].any():
        print('  timeout eps: start mts', np.unique(mts[st][to[last]], return_counts=True), ' last mts', np.unique(mts[last][to[last]], return_counts=True))
    gs = d['next_global_step']
    print(f'  global step range {gs.min()}..{gs.max()}; rows per gs (min/median/max): {np.bincount(gs).min()}/{np.median(np.bincount(gs))}/{np.bincount(gs).max()}; 0.6-quantile gs {np.quantile(gs, 0.6)}')
    # gs monotonic within episode, consecutive?
    dg = np.diff(gs)[same]
    print('  within-episode gs increments:', np.unique(dg, return_counts=True))
    print(f'  max L {L.max()}, L of start0 & me: median {np.median(L[s0 & me[last]]) if (s0&me[last]).any() else np.nan}, min {L[s0 & me[last]].min() if (s0&me[last]).any() else np.nan}, max {L[s0 & me[last]].max() if (s0&me[last]).any() else np.nan}')
