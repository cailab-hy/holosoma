"""Structural checks on the 1-D columns: episode contiguity, step increments, done flags, timeouts."""
import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
for tag in ['THX', 'CAP', 'W48', 'G1']:
    d = dict(np.load(C + f'scal_{tag}.npz'))
    eid = d['episode_id']; N = len(eid)
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; last = en - 1; L = en - st
    nblk = len(st); nuniq = len(np.unique(eid))
    same = np.r_[eid[1:] == eid[:-1]]
    mts = d['motion_time_step']; gs = d['next_global_step']; es = d['next_episode_step']
    dmts = np.diff(mts)[same]; dgs = np.diff(gs)[same]; des = np.diff(es)[same]
    dn = d['dones'].astype(bool); bt = d['next_done_bad_tracking'].astype(bool); me = d['next_done_motion_ends'].astype(bool)
    to = d['next_done_timeout'].astype(bool); se = d['next_done_segment_ends'].astype(bool); tr = d['truncations'].astype(bool)
    islast = np.zeros(N, bool); islast[last] = True
    print(f'===== {tag}: rows {N}, episode blocks {nblk}, unique ids {nuniq}, gs range [{gs.min()}, {gs.max()}], mts range [{mts.min()}, {mts.max()}]')
    print(f'  within-episode increments: mts {np.unique(dmts)[:5]} gs {np.unique(dgs)[:5]} next_episode_step {np.unique(des)[:5]}; first-row next_episode_step values {np.unique(es[st])[:5]}')
    print(f'  dones at non-last rows: {(dn & ~islast).sum()}; last rows without done: {(~dn[last]).sum()}; done != OR(bt,me,to,se): {(dn != (bt|me|to|se)).sum()}')
    print(f'  flags on last rows: bad {bt[last].sum()} me {me[last].sum()} timeout {to[last].sum()} segment_ends {se[last].sum()} | overlaps bt&me {(bt&me).sum()} bt&to {(bt&to).sum()} me&to {(me&to).sum()}')
    print(f'  truncations total {tr.sum()} (on last rows {tr[last].sum()}; == timeout? {(tr == to).all()}, tr&~to {(tr&~to).sum()}, to&~tr {(to&~tr).sum()})')
    print(f'  episode_length == block length: {(d["episode_length"][st] == L).all()} ; episode_length constant in block: {(np.repeat(d["episode_length"][st], L) == d["episode_length"]).all()} ; episode_data_complete all 1: {d["episode_data_complete"].all()}')
    print(f'  episode length: max {L.max()} p99.9 {np.percentile(L, 99.9):.0f}; last-row gs max {gs[last].max()}; latest episode start gs {gs[st].max()}')
    s0 = mts[st] == 0
    print(f'  start mts: share at 0 {100*s0.mean():.1f}%; distinct start mts {len(np.unique(mts[st]))}; last-row mts of motion_end episodes: {np.unique(mts[last][me[last]])[:6]}')
    tol = to[last]
    if tol.any():
        print(f'  timeout episodes: n {tol.sum()}, lengths {np.unique(L[tol])[:8]}, start mts {np.unique(mts[st][tol])[:8]}, last mts p50 {np.median(mts[last][tol]):.0f} range [{mts[last][tol].min()},{mts[last][tol].max()}], start gs range [{gs[st][tol].min()},{gs[st][tol].max()}], from start 0: {(tol & s0).sum()}')
    # global step ordering of episode starts (are episodes written in completion order?)
    print(f'  episode blocks sorted by last-row gs: {np.all(np.diff(gs[last]) >= 0)} ; by start gs: {np.all(np.diff(gs[st]) >= 0)}')
    ret = d['episode_return']; rs = np.add.reduceat(d['rewards'].astype(np.float64), st)
    print(f'  episode_return vs sum(rewards): max abs diff {np.abs(ret[st] - rs).max():.2e}')
