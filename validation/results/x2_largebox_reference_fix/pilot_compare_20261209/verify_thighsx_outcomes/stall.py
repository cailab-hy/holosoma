import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/thighsx_verify/outcomes/cache/'
for tag in ['THX', 'CAP', 'W48', 'G1']:
    d = dict(np.load(C + f'scal_{tag}.npz'))
    eid = d['episode_id']; N = len(eid); mts = d['motion_time_step']; es = d['next_episode_step']
    b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]; L = en - st
    same = eid[1:] == eid[:-1]
    z = np.flatnonzero(same & (np.diff(mts) == 0))
    epz = np.unique(eid[z])
    print(tag, 'zero-increment rows', len(z), 'in episodes', len(epz), 'mts at stall', np.unique(mts[z], return_counts=True)[0][:10], np.unique(mts[z], return_counts=True)[1][:10])
    s2 = st[es[st] == 2]
    print('   episodes whose first row next_episode_step==2:', len(s2), 'start mts', np.unique(mts[s2])[:5], 'lengths', np.unique(L[es[st] == 2])[:5])
    # episodes with stalls: start mts, length, outcome
    m = np.isin(eid[st], epz)
    print('   stall episodes: start mts', np.unique(mts[st][m], return_counts=True), 'len p50', np.median(L[m]) if m.any() else None,
          'me', d['next_done_motion_ends'][en-1][m].sum(), 'to', d['next_done_timeout'][en-1][m].sum(), 'bt', d['next_done_bad_tracking'][en-1][m].sum())
    # mts at stall vs motion_phase
    if len(z):
        i = z[0]; e = eid[i]; r = np.flatnonzero(eid == e)
        print('   example episode rows mts', mts[r][:12], '... stall run lengths:', np.unique(np.diff(np.flatnonzero(np.diff(mts[r]) != 0)), return_counts=True))
