import numpy as np
S='/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/pilot_verify/outcomes/cache/'
for n in ['BASE','CAP','G1S','G1']:
    d=dict(np.load(S+n+'_scalars.npz'))
    eid=d['episode_id']; mts=d['motion_time_step']; N=len(eid)
    b=np.flatnonzero(np.diff(eid)!=0)+1; starts=np.r_[0,b]; ends=np.r_[b,N]; last=ends-1
    inner=np.setdiff1d(np.arange(N-1), last)
    dm=mts[inner+1]-mts[inner]
    print(n,'freeze rows at mts!=0:', np.sum((dm==0)&(mts[inner]!=0)), ' frac of mts==0 rows that stay', np.mean(dm[mts[inner]==0]==0))
    gs0=d['next_global_step'][starts]; gse=d['next_global_step'][last]
    es0=d['next_episode_step'][starts]
    # ordering of rows vs time
    print('  rows ordered by end gstep?', np.all(np.diff(gse)>=0), ' frac monotone', np.mean(np.diff(gse)>=0))
    # initial 256 episodes
    init=es0==2
    print('  init eps: start gstep', np.unique(gs0[init])[:3], 'start mts0 frac', np.mean(mts[starts][init]==0))
    # episode id vs start time
    print('  eid order vs start gstep corr', np.corrcoef(eid[starts], gs0)[0,1])
    # number of start0 episodes in late windows
    s0=mts[starts]==0
    for thr in [6000]:
        w=gs0>=thr; we=gse>=thr
        print(f'  start-window: eps {w.sum()}, start0 {np.sum(w&s0)}; end-window eps {we.sum()} start0 {np.sum(we&s0)}')
    # by row index late 40%
    r=starts>=int(0.6*N)
    print(f'  row-index late40: eps {r.sum()} start0 {np.sum(r&s0)}')
