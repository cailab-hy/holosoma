"""Own structural checks of the episode layout from the 1-D columns."""
import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1mhp_verify/outcomes/cache/'
for tag in ['HP', 'GM', 'W48', 'G1']:
    d = np.load(C + f'c1d_{tag}.npz'); d = {k: d[k] for k in d.files}
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; L = en - st; la = en - 1
    inner = np.ones(N, bool); inner[la] = False
    f = {k: d['next_done_' + k].astype(bool) for k in ['bad_tracking', 'motion_ends', 'timeout', 'segment_ends']}
    dn, tr = d['dones'].astype(bool), d['truncations'].astype(bool)
    mts = d['motion_time_step'].astype(np.int64); gs = d['next_global_step'].astype(np.int64); same = eid[1:] == eid[:-1]
    nflag = (f['bad_tracking'].astype(int) + f['motion_ends'] + f['timeout'])[la]
    print(f'== {tag}: rows {N}, episodes {len(st)}, unique ids {len(np.unique(eid))}, episode_length field == run length: {bool((d["episode_length"][st] == L).all())}, '
          f'complete flag all: {bool(d["episode_data_complete"].all())}, next_episode_step == 1..L: {bool((d["next_episode_step"] == (np.arange(N) - np.repeat(st, L) + 1)).all())}')
    print(f'   inner rows with done/trunc/bt/me/to: {int(dn[inner].sum())}/{int(tr[inner].sum())}/{int(f["bad_tracking"][inner].sum())}/{int(f["motion_ends"][inner].sum())}/{int(f["timeout"][inner].sum())}; '
          f'segment_ends total {int(f["segment_ends"].sum())} | last rows: without done|trunc {int((~(dn | tr))[la].sum())}, exactly one flag {int((nflag == 1).sum())}, none {int((nflag == 0).sum())}, two+ {int((nflag > 1).sum())} '
          f'(bt&me {int((f["bad_tracking"] & f["motion_ends"])[la].sum())}, me&to {int((f["motion_ends"] & f["timeout"])[la].sum())}, bt&to {int((f["bad_tracking"] & f["timeout"])[la].sum())})')
    di = np.diff(mts)[same]; dg = np.diff(gs)[same]
    print(f'   mts {mts.min()}..{mts.max()}, within-episode mts steps {dict(zip(*[v.tolist() for v in np.unique(di, return_counts=True)]))}, gs steps {np.unique(dg).tolist()}, '
          f'motion-end last-row mts {np.unique(mts[la][f["motion_ends"][la]]).tolist()[:6]}, timeout lengths {np.unique(L[f["timeout"][la]]).tolist()[:8]}')
    sm = mts[st]
    print(f'   gs {gs.min()}..{gs.max()}, start gs max {gs[st].max()}, last gs max {gs[la].max()}, L max {L.max()}, start-mts==0 share {100 * (sm == 0).mean():.1f}%, '
          f'start mts hist [0,1,100,200,300,385,425,525]: {np.histogram(sm, [0, 1, 100, 200, 300, 385, 425, 525])[0].tolist()}')
    ret = np.add.reduceat(d['rewards'].astype(np.float64), st)
    r = d['rewards']
    print(f'   sum(rewards) vs episode_return max diff {np.abs(ret - d["episode_return"][st]).max():.1e}; rewards [{r.min():.3f}, {r.max():.3f}] p0.1 {np.percentile(r, 0.1):.3f}, rows < -0.3: {int((r < -0.3).sum())}, < 0: {100*(r < 0).mean():.2f}%')
    # envs: rows per gs
    cnt = np.bincount(gs)
    print(f'   rows per global step: p50 {np.median(cnt[cnt > 0]):.0f}, min {cnt[cnt > 0].min()}, max {cnt.max()}; steps 9400..10000 rows/step p50 {np.median(cnt[9400:]):.0f}')
