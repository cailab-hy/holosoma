"""Commanded PD torque of every joint from an episode dataset: tau = kp*(a - q_rel) - kd*qd (action scale 1, target = default + a).

critic_observations are concatenated in sorted term order: actions(29) base_ang_vel(3) base_lin_vel(3)
dof_pos(29, relative to default) dof_vel(29) ... ; the dataset 'actions' column is the action taken at the row.
"""
import sys, json
import h5py, numpy as np

def run(path, names, kp, kd, lim, out):
    with h5py.File(path, "r") as f:
        n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
        ep = f["episode_id"][:n].reshape(-1); step = f["motion_time_step"][:n].reshape(-1)
        bad = f["next_done_bad_tracking"][:n].reshape(-1) > 0; end = f["next_done_motion_ends"][:n].reshape(-1) > 0
        gs = f["next_global_step"][:n].reshape(-1)
        sat = np.zeros((n, len(names)), bool); ratio = np.zeros((n, len(names)), np.float32)
        check = []
        for lo in range(0, n, 250_000):
            hi = min(n, lo + 250_000)
            co = f["critic_observations"][lo:hi]; a = f["actions"][lo:hi]
            q, qd = co[:, 35:64], co[:, 64:93]
            tau = kp * (a - q) - kd * qd
            ratio[lo:hi] = np.abs(tau) / lim; sat[lo:hi] = ratio[lo:hi] > 1.0
            # layout check: obs 'actions' of row t+1 == dataset action of row t inside an episode
            same = ep[lo + 1:hi] == ep[lo:hi - 1]
            check.append(np.abs(co[1:, 0:29][same] - a[:-1][same]).max() if same.any() else 0.0)
    T = int(step.max()) + 1; B = 20
    b = np.minimum((step / (T - 1) * B).astype(int), B - 1)
    first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]; last = np.r_[first[1:], n] - 1
    late = gs >= 0.7 * gs.max()
    # rows in the 10 steps before a bad-tracking end vs rows of episodes that end successfully
    pre_fail = np.zeros(n, bool)
    for l in last[bad[last]]:
        s = max(l - 9, first[np.searchsorted(first, l, side="right") - 1]); pre_fail[s:l + 1] = True
    succ_ep = np.zeros(n, bool)
    for s, l in zip(first, last):
        if end[l] and not bad[l]: succ_ep[s:l + 1] = True
    res = {"layout_max_abs_diff": float(max(check)), "joints": {}}
    for j, name in enumerate(names):
        res["joints"][name] = {
            "sat_all": float(sat[:, j].mean()), "sat_late": float(sat[late, j].mean()),
            "sat_pre_fail_late": float(sat[pre_fail & late, j].mean()), "sat_success_late": float(sat[succ_ep & late, j].mean()),
            "sat_by_bin_late": [float(sat[late & (b == k), j].mean()) for k in range(B)],
            "ratio_p99_late": float(np.percentile(ratio[late, j], 99)),
        }
    json.dump(res, open(out, "w"))
    print(f"{path.split('/')[-1]}: layout check max |obs.actions[t+1] - actions[t]| = {res['layout_max_abs_diff']:.2e}")

if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1])); run(cfg["path"], cfg["names"], np.array(cfg["kp"]), np.array(cfg["kd"]), np.array(cfg["lim"]), cfg["out"])
