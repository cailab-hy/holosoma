import numpy as np
for tag in ("W48", "CAP"):
    d = np.load(f"cache/feat_{tag}.npz")
    fr = d["frame"].astype(int); gs = d["gs"]; late = gs >= np.quantile(gs, 0.6); arr = d["start_frame"].astype(int) <= fr - 30
    a = d["a3"][:, 1]; wp = d["wp_true"]; bias = wp - d["q15"][:, 13]
    bnd = 0.886 if tag == "W48" else 0.314
    for s, (lo, hi) in (("hold1", (30, 60)), ("rise1", (60, 105)), ("hold2", (255, 285)), ("rise2", (285, 325))):
        m = late & arr & (fr >= lo) & (fr < hi)
        ceil = 40 * (bnd + (wp[m] - bias[m]))  # max static backward P torque = 40*(q_rel - (-bound))
        ceil = np.minimum(ceil, 48 if tag == "W48" else 24)
        tm = -d["tau_pm"][m]
        heel = np.maximum(d["heel_L"][m], d["heel_R"][m]); toe = np.maximum(d["toe_L"][m], d["toe_R"][m])
        print(f"{tag} {s}: action within 1/2/5 deg of the backward bound {100*np.mean(a[m] < -bnd+np.radians(1)):.0f}/{100*np.mean(a[m] < -bnd+np.radians(2)):.0f}/{100*np.mean(a[m] < -bnd+np.radians(5)):.0f}%;"
              f" static P ceiling 40*(bound+q) p50 {np.median(ceil):.1f} Nm, cmd |tau| / ceiling p50 {np.median(tm/ceil):.2f};"
              f" heel lifted >1.5cm {100*np.mean(heel>0.015):.0f}%, toe lifted >1.5cm {100*np.mean(toe>0.015):.0f}%, heel p90 {100*np.percentile(heel,90):.1f} toe p90 {100*np.percentile(toe,90):.1f} cm")
