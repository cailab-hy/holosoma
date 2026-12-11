"""Own structural checks of the episode layout (all tags)."""
import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/g1matched_verify/outcomes/cache/'
for tag in ['GM', 'BASE', 'W48', 'G1', 'CAP', 'THX']:
    d = dict(np.load(C + f'scal_{tag}.npz')); eid = d['episode_id']; N = len(eid)
    cut = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, cut]; en = np.r_[cut, N]; L = en - st; la = en - 1
    notlast = np.ones(N, bool); notlast[la] = False
    dn, tr = d['dones'].astype(bool), d['truncations'].astype(bool)
    bt, me, to, se = (d[k].astype(bool) for k in ['next_done_bad_tracking', 'next_done_motion_ends', 'next_done_timeout', 'next_done_segment_ends'])
    mts = d['motion_time_step'].astype(np.int64); gs = d['next_global_step'].astype(np.int64); same = eid[1:] == eid[:-1]
    inc = np.diff(mts)[same]; ginc = np.diff(gs)[same]
    excl = (bt.astype(int) + me + to)[la]
    print(f'== {tag}: rows {N} eps {len(st)} unique-ids {len(np.unique(eid))} | ep_length field ok {bool((d["episode_length"][st] == L).all())} | complete all {bool(d["episode_data_complete"].all())}')
    print(f'   done/trunc/flags on non-last rows: dn {int(dn[notlast].sum())} tr {int(tr[notlast].sum())} bt {int(bt[notlast].sum())} me {int(me[notlast].sum())} to {int(to[notlast].sum())} se {int(se.sum())}'
          f' | last rows: no done|trunc {int((~(dn | tr))[la].sum())}, flags exactly one {int((excl == 1).sum())}/{len(la)}, none {int((excl == 0).sum())}, >1 {int((excl > 1).sum())}')
    print(f'   mts range {mts.min()}..{mts.max()} | within-ep mts increments {dict(zip(*[x.tolist() for x in np.unique(inc, return_counts=True)]))}'
          f' | motion-end last mts {np.unique(mts[la][me[la]]).tolist()} | gs increments {np.unique(ginc).tolist()}')
    print(f'   gs {gs.min()}..{gs.max()} | L max {L.max()} | timeout L {np.unique(L[to[la]]).tolist()} | max start gs {gs[st].max()} | max last gs {gs[la].max()}'
          f' | latest start whose episode ends after 9999: n/a (dropped) ; eps with start gs > 9400: {int((gs[st] > 9400).sum())}, their max L {L[gs[st] > 9400].max() if (gs[st] > 9400).any() else 0}')
    # start-0 hold at mts 0: P(stay)
    z = same & (mts[:-1] == 0)
    sm = d['motion_time_step'][st]
    print(f'   start mts==0 share {100*(sm == 0).mean():.1f}% | P(stay at mts0) {np.mean(np.diff(mts)[z] == 0):.3f} | start mts hist [0,1,100,200,300,385,425,525]: {np.histogram(sm, [0, 1, 100, 200, 300, 385, 425, 525])[0].tolist()}')
    # reward / return consistency
    ret = np.add.reduceat(d['rewards'].astype(np.float64), st)
    print(f'   episode_return == sum(rewards): max abs diff {np.abs(ret - d["episode_return"][st]).max():.2e} | mc_return[first] vs return (gamma?) first-row ratio p50 {np.median(d["mc_return"][st] / np.where(np.abs(ret) > 1e-6, ret, np.nan)):.3f}')
