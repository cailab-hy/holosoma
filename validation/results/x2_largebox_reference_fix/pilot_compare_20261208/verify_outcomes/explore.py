import numpy as np
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/cache/'
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+n+'_scalars.npz'))
    eid=d['episode_id']; mts=d['motion_time_step']; N=len(eid)
    b=np.flatnonzero(np.diff(eid)!=0)+1; starts=np.r_[0,b]; ends=np.r_[b,N]
    L=ends-starts
    ne=len(starts); uniq=len(np.unique(eid))
    print(f'== {n}: rows {N}, segments {ne}, unique ids {uniq}, eid sorted? {np.all(np.diff(eid)>=0)}')
    print('  mts min/max', mts.min(), mts.max(), 'phase max', d['motion_phase'].max(), 'gstep range', d['next_global_step'].min(), d['next_global_step'].max())
    # episode_length consistency
    print('  episode_length==segment len', np.all(d['episode_length'][starts]==L))
    last=ends-1
    print('  last row dones=1 frac', d['dones'][last].mean(), ' non-last dones', d['dones'][np.setdiff1d(np.arange(N), last)].sum())
    bt=d['next_done_bad_tracking'][last]; me=d['next_done_motion_ends'][last]; to=d['truncations'][last]; se=d['next_done_segment_ends'][last]; ndt=d['next_done_timeout'][last]
    print('  end reasons: bad', bt.sum(), 'motion_end', me.sum(), 'trunc', to.sum(), 'seg', se.sum(), 'both bad&me', (bt&me).sum(), 'none', ((bt==0)&(me==0)&(to==0)).sum())
    # within episode: global step increments by 1, next_episode_step increments by 1
    gs=d['next_global_step']; es=d['next_episode_step']
    inner=np.setdiff1d(np.arange(N-1), last)
    print('  inner gstep diff==1', np.mean(gs[inner+1]-gs[inner]==1), ' episode_step diff==1', np.mean(es[inner+1]-es[inner]==1))
    print('  first-row episode_step values', np.unique(es[starts], return_counts=True)[0][:5], np.unique(es[starts], return_counts=True)[1][:5])
    # mts steps within episode
    dm=mts[inner+1]-mts[inner]
    u,c=np.unique(dm,return_counts=True); print('  mts diffs inside eps', dict(zip(u.tolist(),c.tolist())))
    s0=mts[starts]
    print('  start mts==0 frac', np.mean(s0==0), ' n start0', (s0==0).sum())
    print('  end mts at motion_end', np.unique(mts[last][me==1], return_counts=True))
    print('  end mts at trunc', np.unique(mts[last][to==1], return_counts=True)[0][:10])
    print('  L at trunc', np.unique(L[to[:]==1])[:10] if to.sum() else None)
