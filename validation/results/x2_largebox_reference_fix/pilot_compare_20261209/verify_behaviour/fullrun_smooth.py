import numpy as np
DT = 0.02
def longest(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best * DT
for tag in ("W48",):
    d = np.load(f"cache/feat_{tag}.npz")
    eid = d["eid"]; fr = d["frame"].astype(int); tm = d["tau_pm"]; mend = d["mend"]; gs = d["gs"]
    last = np.r_[eid[1:] != eid[:-1], True]; ends = np.flatnonzero(last); starts = np.r_[0, ends[:-1] + 1]
    late = gs[starts] >= np.quantile(gs, 0.6)
    full = (fr[starts] == -100) & (mend[ends] == 1) & late
    res = {}
    for st, en in zip(starts[full], ends[full]):
        f = fr[st:en + 1]; t = tm[st:en + 1]
        for w in (1, 5, 10):
            ts = np.convolve(t, np.ones(w) / w, mode="same") if w > 1 else t
            for nm, (lo, hi) in (("s1", (0, 105)), ("s2", (210, 325))):
                mm = (f >= lo) & (f < hi)
                for th in (24, 36):
                    x = np.abs(ts[mm]) > th
                    res.setdefault((w, nm, th, "tot"), []).append(x.sum() * DT)
                    res.setdefault((w, nm, th, "run"), []).append(longest(x))
    print(f"{tag}: {full.sum()} late full runs; commanded waist-pitch torque (substep mean) smoothed over w steps")
    for w in (1, 5, 10):
        for nm in ("s1", "s2"):
            s = []
            for th in (24, 36):
                tot = np.array(res[(w, nm, th, "tot")]); run = np.array(res[(w, nm, th, "run")])
                s.append(f">{th} Nm total p10/50/90 {np.percentile(tot,10):.2f}/{np.median(tot):.2f}/{np.percentile(tot,90):.2f} s, longest {np.percentile(run,10):.2f}/{np.median(run):.2f}/{np.percentile(run,90):.2f} s")
            print(f"  w={w:2d} ({w*20} ms) {nm}: " + "; ".join(s))
