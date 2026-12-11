import numpy as np
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
W = {'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'hold2': (255, 285), 'rise2': (285, 325)}
for tag, lim in [('W48', 0.314), ('CAP', 0.314), ('G1', 0.52), ('BASE', 0.314)]:
    h = np.load(C + f'health_{tag}.npz'); s = np.load(C + f'scal_{tag}.npz')
    eid = s['episode_id']; N = len(eid); b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]
    smts = np.repeat(s['motion_time_step'][st], en - st)
    mts = s['motion_time_step']; clip = mts - 100; gs = s['next_global_step']
    base = (gs >= 6000) & (gs <= 9399) & (smts <= mts - 30)
    wq, wa = h['wp_q'], h['wp_a']
    print(tag + ': ' + ' | '.join(f"{k}: q>0.9stop {100*(wq[m]>0.9*lim).mean():4.1f}%, q p50 {np.median(wq[m]):+.3f}, target>stop {100*(wa[m]>lim).mean():4.1f}%, target p50 {np.median(wa[m]):+.3f}" for k, (a, c) in W.items() for m in [base & (clip >= a) & (clip < c)]))
