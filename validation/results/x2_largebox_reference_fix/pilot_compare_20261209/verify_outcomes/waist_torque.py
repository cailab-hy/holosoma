"""Waist-pitch PD target vs action bound, estimated PD torque (kp 40, kd 5, default 0) vs effort cap, per window."""
import numpy as np, h5py
C = '/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/waist48_verify/outcomes/cache/'
D = {'W48': ('offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_waist48_fc_e48_b0.886_handw3.0_dataset.h5', 0.886, 48.0),
     'CAP': ('offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_cap22fc_dataset.h5', 0.314, 24.0)}
W = {'hold1': (30, 60), 'rise1': (60, 105), 'carry': (105, 210), 'hold2': (255, 285), 'rise2': (285, 325)}
for tag, (p, bnd, eff) in D.items():
    h = np.load(C + f'health_{tag}.npz'); s = np.load(C + f'scal_{tag}.npz')
    with h5py.File('/home/cai/holosoma/' + p, 'r') as f:
        qd = f['critic_observations'][:, 64 + 13]
    eid = s['episode_id']; N = len(eid); b = np.flatnonzero(eid[1:] != eid[:-1]) + 1; st = np.r_[0, b]; en = np.r_[b, N]
    smts = np.repeat(s['motion_time_step'][st], en - st)
    mts = s['motion_time_step']; clip = mts - 100; gs = s['next_global_step']
    base = (gs >= 6000) & (gs <= 9399) & (smts <= mts - 30)
    q, a = h['wp_q'], h['wp_a']
    tau = np.clip(40 * (a - q) - 5 * qd, -eff, eff)  # first-substep estimate
    out = []
    for k, (lo, hi) in W.items():
        m = base & (clip >= lo) & (clip < hi)
        out.append(f"{k}: |target|>0.95*bound {100*(np.abs(a[m])>0.95*bnd).mean():4.1f}%, target<-0.314 {100*(a[m]<-0.314).mean():4.1f}%, tau p50 {np.median(tau[m]):+5.1f} Nm, |tau| at cap {100*(np.abs(40*(a[m]-q[m])-5*qd[m])>=eff).mean():4.1f}%")
    print(tag + ' | ' + ' | '.join(out))
