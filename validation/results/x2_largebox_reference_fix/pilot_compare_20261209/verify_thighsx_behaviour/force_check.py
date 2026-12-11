#!/usr/bin/env python3
"""Hand-force robustness checks on a THX sample (hsretargeting python).  usage: python -B force_check.py DIR

Sample: settled rows (>= 30 steps since reset) in the reference hand-on-thigh phases, interval-ID valid, waist off its stop,
a hand within 5 mm of its thigh / shin. Fits (friction pyramid mu 1, NNLS, weights as mjfeat.py):
  A  ID gap, all 17 upper-body equations (= mjfeat)
  B  ID gap without the 6 wrist equations -> predicted wrist torques (out of sample) vs the commanded ones
  C  static gap (qvel = qacc = 0), all 17 equations
  D  static gap without the wrist equations
Also: lever of a vertical hand force about the waist-pitch axis in the reference holds, per-hand split, friction use.
"""
import sys

import numpy as np

D = sys.argv[1]
sys.argv = ["mjfeat.py", "THX", D]
src = open(f"{D}/mjfeat.py").read().split("if __name__")[0]
exec(src)  # noqa: S102  (own helper code: build, Geo, pair_dist, constants)

_r = np.load(f"{D}/cache/raw_THX.npz")
r = {k: _r[k] for k in ("frame", "kstep", "eid", "qo", "pp", "pq", "ref_q", "ref_root")}
_mj = np.load(f"{D}/cache/mj_THX.npz")
mj = {k: _mj[k] for k in ("d_thigh", "d_shin", "id_valid", "q", "tau_m", "id_u", "static_u", "lever")}
_bz = np.load(f"{D}/cache/bias_THX.npz")
bz = {k: _bz[k] for k in _bz.files}
bmap = dict(zip(bz["eids"].tolist(), range(len(bz["eids"]))))
fr = r["frame"]
dmin = np.minimum(mj["d_thigh"], mj["d_shin"])
ph = ((fr >= 0) & (fr < 93)) | ((fr >= 213) & (fr < 325))
cand = np.flatnonzero((r["kstep"] >= 30) & ph & (mj["id_valid"] == 1) & (mj["q"][:, 13] < 0.305) & (dmin < 0.005).any(1))
rng = np.random.default_rng(0)
S = np.sort(rng.choice(cand, min(40000, len(cand)), replace=False))
mi = build(False)
di = mujoco.MjData(mi)
geo = Geo(mi)
jacp = np.zeros((3, mi.nv))
WR = [UP.index(j) for j in (19, 20, 21, 26, 27, 28)]  # wrist yaw/pitch/roll both sides
WPR = {0: [UP.index(20), UP.index(21)], 1: [UP.index(27), UP.index(28)]}


def fit(Aw, gw, keep, nrms):
    cols, E = [], []
    for kk, nrm in enumerate(nrms):
        t1 = np.cross(nrm, [1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.cross(nrm, [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nrm, t1)
        for e in (nrm + t1, nrm - t1, nrm + t2, nrm - t2):
            E.append((kk, e))
            cols.append(Aw[:, 3 * kk:3 * kk + 3] @ e)
    lam, _ = nnls(np.array(cols).T[keep], gw[keep])
    f = np.zeros((len(nrms), 3))
    for (kk, e), l in zip(E, lam):
        f[kk] += l * e
    return f


res = {k: [] for k in ("fnA", "fnB", "fnC", "fnD", "wpred_B", "wcmd", "wpred_D", "side_fn", "ft_fn", "nz", "frame", "rowsel", "wid")}
for i in S:
    b = bz["bias"][bmap[int(r["eid"][i])]]
    q = r["qo"][i].astype(np.float64) + DEFAULT + b
    di.qpos[:3], di.qpos[3:7], di.qpos[7:] = r["pp"][i], r["pq"][i], q
    mujoco.mj_kinematics(mi, di)
    mujoco.mj_comPos(mi, di)
    sides = [k for k in (0, 1) if dmin[i, k] < 0.010]
    Js, nrms = [], []
    for k in sides:
        s = SIDES[k]
        dt_, ch, ct, nrm, rh = pair_dist(di, geo, geo.hand[s], geo.thigh[s])
        ds_, ch2, ct2, nrm2, _ = pair_dist(di, geo, geo.hand[s], geo.shin[s])
        if ds_ < dt_:
            ch, nrm = ch2, nrm2
        mujoco.mj_jac(mi, di, jacp, None, ch - nrm * rh, geo.hand_body[s])
        Js.append(jacp[:, [6 + j for j in UP]].copy())
        nrms.append(nrm)
    A = np.hstack([J.T for J in Js])
    tau = mj["tau_m"][i, UP].astype(np.float64)
    sig = SIG0 + 0.1 * np.abs(tau)
    w = 1 / sig
    Aw = A * w[:, None]
    keep = np.ones(17, bool)
    keepnw = keep.copy()
    keepnw[WR] = False
    out = {}
    for lab, gap, kp in (("A", mj["id_u"][i] - tau, keep), ("B", mj["id_u"][i] - tau, keepnw),
                         ("C", mj["static_u"][i] - tau, keep), ("D", mj["static_u"][i] - tau, keepnw)):
        out[lab] = fit(Aw, gap * w, kp, nrms)
        res["fn" + lab].append(sum(out[lab][kk] @ nrms[kk] for kk in range(len(nrms))))
    # predicted wrist p/r motor torque from fit B / D: tau_cmd = ID - J^T f
    for lab, base in (("B", mj["id_u"][i]), ("D", mj["static_u"][i])):
        tp = base - A @ np.concatenate(out[lab])
        res["wpred_" + lab].append(np.r_[tp[WPR[0]], tp[WPR[1]]])
    res["wcmd"].append(np.r_[tau[WPR[0]], tau[WPR[1]]])
    res["wid"].append(np.r_[mj["id_u"][i][WPR[0]], mj["id_u"][i][WPR[1]]])
    sf = np.zeros(2)
    ft = []
    for kk, k in enumerate(sides):
        f = out["C"][kk]
        fn = f @ nrms[kk]
        sf[k] = fn
        ft.append(np.linalg.norm(f - fn * nrms[kk]) / max(fn, 1e-6) if fn > 1 else np.nan)
        res["nz"].append(nrms[kk][2])
    res["side_fn"].append(sf)
    res["ft_fn"].append(np.nanmean(ft) if ft else np.nan)
    res["frame"].append(fr[i])
    res["rowsel"].append(i)
R = {k: np.array(v) for k, v in res.items() if k != "nz"}
nz = np.array(res["nz"])


def P(x, p=(10, 50, 90), f="{:.1f}"):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "/".join(f.format(v) for v in np.percentile(x, p))


hold = ((R["frame"] >= 10) & (R["frame"] < 66)) | ((R["frame"] >= 235) & (R["frame"] < 300))
L = []
L.append(f"== hand-force checks, THX sample n {len(S)} (holds: ref lean >= 48, n {hold.sum()})")
for lab, desc in (("A", "ID gap, 17 eqs"), ("B", "ID gap, no wrist eqs"), ("C", "static gap, 17 eqs"), ("D", "static gap, no wrist eqs")):
    L.append(f"  total normal force [{desc}] all p10/50/90 {P(R['fn'+lab], f='{:.0f}')} N | holds {P(R['fn'+lab][hold], f='{:.0f}')} N")
L.append(f"  per hand (fit C, holds) L {P(R['side_fn'][hold, 0], f='{:.0f}')} R {P(R['side_fn'][hold, 1], f='{:.0f}')} N; tangential/normal (fit C) p50/p90 {P(R['ft_fn'], (50, 90), '{:.2f}')}")
wc, wb, wd = R["wcmd"], R["wpred_B"], R["wpred_D"]
for lab, wp in (("B (ID)", wb), ("D (static)", wd)):
    c = np.corrcoef(wc.ravel(), wp.ravel())[0, 1]
    sg = np.mean(np.sign(wc) == np.sign(wp))
    L.append(f"  out-of-sample wrist p/r torque predicted by fit {lab}: |pred| p50/p90/p99 {P(np.abs(wp), (50, 90, 99), '{:.2f}')} Nm, share |pred| > 2.2: {100*np.mean(np.abs(wp) > 2.2):.0f}%;"
             f" vs commanded: corr {c:.2f}, same sign {100*sg:.0f}%, |pred - cmd| p50 {np.median(np.abs(wp - wc)):.2f} Nm")
    for j, nm in enumerate(("L wrist pitch", "L wrist roll", "R wrist pitch", "R wrist roll")):
        L.append(f"      {nm}: cmd p10/50/90 {P(wc[:, j], f='{:+.2f}')} | pred {P(wp[:, j], f='{:+.2f}')} | ID (no contact) p50 {np.median(R['wid'][:, j]):+.2f}")
open(f"{D}/out_force_check.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# reference lever of a vertical hand force about the waist pitch axis, design hand force for comparison
rq, rr = r["ref_q"], r["ref_root"]
lev, levp = [], []
for f in list(range(10, 66)) + list(range(235, 300)):
    di.qpos[:7], di.qpos[7:] = rr[f], rq[f]
    mujoco.mj_kinematics(mi, di)
    mujoco.mj_comPos(mi, di)
    for k, s in enumerate(SIDES):
        dt_, ch, ct, nrm, rh = pair_dist(di, geo, geo.hand[s], geo.thigh[s])
        mujoco.mj_jac(mi, di, jacp, None, ch - nrm * rh, geo.hand_body[s])
        lev.append(jacp[2, 6 + 13])
        levp.append(jacp[:, 6 + 13] @ nrm)
mjl = mj["lever"][R["rowsel"][hold]]
print(f"[lever] vertical-force lever about waist pitch: reference holds p50 {100*np.median(lev):.1f} cm (along the contact normal {100*np.median(levp):.1f} cm);"
      f" THX hold sample p50 {100*np.nanmedian(mjl):.1f} cm")
with open(f"{D}/out_force_check.txt", "a") as fh:
    fh.write(f"[lever] vertical-force lever about waist pitch: reference holds p50 {100*np.median(lev):.1f} cm (along the contact normal {100*np.median(levp):.1f} cm);"
             f" THX hold sample p50 {100*np.nanmedian(mjl):.1f} cm\n")
