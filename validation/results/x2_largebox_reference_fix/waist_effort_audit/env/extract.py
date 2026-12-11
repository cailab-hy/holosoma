"""Extract waist pitch/roll columns (q_rel, qd, a, next q_rel, next qd, ref q) plus bookkeeping into a small npz."""
import sys

import h5py
import numpy as np

path, out = sys.argv[1], sys.argv[2]
with h5py.File(path, "r") as f:
    n = int(f.attrs.get("num_samples", f["episode_id"].shape[0]))
    d = {k: f[k][:n] for k in ("episode_id", "motion_time_step", "next_global_step", "next_done_bad_tracking", "next_done_motion_ends")}
    cols = {x: np.zeros((n, 2), np.float32) for x in ("q", "qd", "a", "qn", "qdn", "ref", "aprev")}
    for s in range(0, n, 250_000):
        e = min(n, s + 250_000)
        co = f["critic_observations"][s:e, 0:122]
        nco = f["next_critic_observations"][s:e, 35:93]
        act = f["actions"][s:e, 13:15]
        cols["aprev"][s:e] = co[:, 13:15]
        cols["q"][s:e] = co[:, 35 + 13:35 + 15]
        cols["qd"][s:e] = co[:, 64 + 13:64 + 15]
        cols["ref"][s:e] = co[:, 93 + 13:93 + 15]
        cols["qn"][s:e] = nco[:, 13:15]
        cols["qdn"][s:e] = nco[:, 29 + 13:29 + 15]
        cols["a"][s:e] = act
np.savez(out, **d, **cols)
print(out, n)
