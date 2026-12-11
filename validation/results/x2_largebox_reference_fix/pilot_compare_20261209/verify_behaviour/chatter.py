import numpy as np
for tag in ("W48", "CAP"):
    d = np.load(f"cache/feat_{tag}.npz")
    fr = d["frame"].astype(int); gs = d["gs"]; late = gs >= np.quantile(gs, 0.6); arr = d["start_frame"].astype(int) <= fr - 30
    sn = d["same_next"]
    a = d["a3"][:, 1]; qd = d["qd3"][:, 1]; t = d["tau_p0"]; wp = d["wp_true"]; ln = d["lean"]
    for s, (lo, hi) in (("hold1", (30, 60)), ("hold2", (255, 285)), ("rise1", (60, 105)), ("rise2", (285, 324))):
        m = np.flatnonzero(late & arr & sn & (fr >= lo) & (fr < hi - 1))
        da = np.degrees(np.abs(a[m + 1] - a[m])); dt_ = np.abs(t[m + 1] - t[m]); dq = np.degrees(np.abs(wp[m+1]-wp[m]))
        sc = np.mean(np.sign(qd[m + 1]) != np.sign(qd[m]))
        dl = np.abs(ln[m+1]-ln[m])
        print(f"{tag} {s}: |d action| p50/p90 {np.median(da):.1f}/{np.percentile(da,90):.1f} deg/step; |qd waist| p50/p90 {np.median(np.abs(qd[m])):.2f}/{np.percentile(np.abs(qd[m]),90):.2f} rad/s;"
              f" |d q| p50/p90 {np.median(dq):.2f}/{np.percentile(dq,90):.2f} deg/step; |d tau| p50/p90 {np.median(dt_):.1f}/{np.percentile(dt_,90):.1f} Nm/step; qd sign flips {100*sc:.0f}% of steps; |d lean| p50/p90 {np.median(dl):.2f}/{np.percentile(dl,90):.2f} deg/step")
