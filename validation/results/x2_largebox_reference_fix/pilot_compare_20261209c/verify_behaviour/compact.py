import sys
import numpy as np
C = sys.argv[1] + "/cache"
H = dict(np.load(f"{C}/post_HP.npz")); G = dict(np.load(f"{C}/post_G1.npz")); R = dict(np.load(f"{C}/post_refs.npz"))
K = [("lean", "{:.0f}"), ("pelz", "{:.2f}"), ("handz", "{:.2f}"), ("knee", "{:.0f}"), ("hip", "{:.0f}"), ("waist", "{:.0f}"), ("thigh", "{:.0f}")]
out = ["per 10-frame window (p50 of settled late-40% rows; refs mean): HP / X2ref / G1 teacher / G1ref; lengths / leg length"]
out.append("frames   | " + " | ".join(f"{k:^23s}" for k, _ in K))
for a in list(range(0, 105, 10)) + list(range(210, 325, 10)):
    b = min(a + 10, 105 if a < 105 else 325)
    mh = (H["kstep"] >= 30) & (H["frame"] >= a) & (H["frame"] < b)
    mg = (G["kstep"] >= 30) & (G["frame"] >= a) & (G["frame"] < b)
    cells = []
    for k, f in K:
        v = [np.median(H[k][mh]), R[f"x2_{k}"][a:b].mean(), np.median(G[k][mg]), R[f"g1_{k}"][a:b].mean()]
        cells.append(f"{'/'.join(f.format(x) for x in v):^23s}")
    out.append(f"{a:3d}-{b-1:3d}  | " + " | ".join(cells))
print("\n".join(out)); open(sys.argv[1] + "/out_compact.txt", "w").write("\n".join(out) + "\n")
