"""Verify the critic_observations layout and action semantics of an X2 FastSAC episode dataset.

Checks on the first N rows:
  1. obs 'actions' block [0:29] of row t+1 == dataset action of row t (same episode)
  2. dof_vel block [64:93] vs finite difference of dof_pos block [35:64] between row t and next row (20 ms)
  3. motion_command joint_pos block [93:122] == motion-file joint_pos[motion_time_step - P] (find P)
  4. tracking: dof_pos_rel + default vs reference joint pos (waist)
"""
import sys
import h5py
import numpy as np

path, motion, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                    0.2, 0.2, 0, -0.3, 0, 0, 0, 0.2, -0.2, 0, -0.3, 0, 0, 0], np.float32)
m = np.load(motion, allow_pickle=True)
mjp = m["joint_pos"][:, 7:].astype(np.float32)
with h5py.File(path, "r") as f:
    co = f["critic_observations"][:N, :151]
    nco = f["next_critic_observations"][:N, 35:93]
    a = f["actions"][:N]
    ep = f["episode_id"][:N]
    mts = f["motion_time_step"][:N]
    done = f["dones"][:N] > 0
    T = int(f["motion_time_step"][:].max()) + 1 if N < 0 else None
same = ep[1:] == ep[:-1]
print(path.split("/")[-1])
print(f"  1) max|obs.actions[t+1]-actions[t]| same-episode: {np.abs(co[1:, 0:29][same] - a[:-1][same]).max():.2e} over {same.sum()} pairs")
# 2) velocity block
q, qd = co[:, 35:64], co[:, 64:93]
qn, qdn = nco[:, 0:29], nco[:, 29:58]
fd = (qn - q) / 0.02
avg = 0.5 * (qd + qdn)
ok = ~done
for j, nm in [(13, "waist_pitch"), (14, "waist_roll"), (3, "left_knee"), (0, "left_hip_pitch")]:
    c = np.corrcoef(fd[ok, j], avg[ok, j])[0, 1]
    r = np.median(np.abs(fd[ok, j] - avg[ok, j]))
    print(f"  2) {nm}: corr(fd(q), mean(qd_t,qd_t+1)) = {c:.4f}, median |diff| = {r:.3f} rad/s, std(qd)={avg[ok, j].std():.3f}")
# 3) reference offset
ref = co[:, 93:122]
best = None
for P in range(0, 201):
    fr = mts - P
    sel = (fr >= 0) & (fr < len(mjp))
    if sel.sum() < 1000:
        continue
    err = np.abs(ref[sel] - mjp[fr[sel]]).max()
    if best is None or err < best[1]:
        best = (P, err, sel.sum())
print(f"  3) motion_command[93:122] == motion joint_pos[mts-P]: best P={best[0]} max abs err {best[1]:.2e} on {best[2]} rows; mts range {mts.min()}..{mts.max()}")
# 4) tracking error of waist
for j, nm in [(13, "waist_pitch"), (14, "waist_roll")]:
    e = (q[:, j] + DEFAULT[j]) - ref[:, j]
    print(f"  4) {nm}: |q_abs - q_ref| median {np.median(np.abs(e)):.3f} p90 {np.percentile(np.abs(e), 90):.3f}; |a| max {np.abs(a[:, j]).max():.4f}")
print(f"  action |a| max per waist joint (bound 0.314 / 0.488): pitch {np.abs(a[:,13]).max():.4f} roll {np.abs(a[:,14]).max():.4f}")
