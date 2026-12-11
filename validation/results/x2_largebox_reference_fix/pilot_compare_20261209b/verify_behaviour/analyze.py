#!/usr/bin/env python3
"""Stage C (hsretargeting python): GM stoop behaviour, waist load sharing, reward decomposition, G1 / W48 comparison.

usage: python -B analyze.py DIR   -> out_analyze.txt
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, sys.argv[1])
from rewterms import terms  # noqa: E402

D = sys.argv[1]
C = f"{D}/cache"
REPO = "/home/cai/holosoma"
X2REF = f"{REPO}/validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz"
G1REF = f"{REPO}/src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
SEG = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "carry": (105, 210), "desc2": (210, 255), "hold2": (255, 285),
       "rise2": (285, 325)}
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def P(x, q=(10, 50, 90), f="{:.1f}", scale=1.0):
    x = np.asarray(x, float) * scale
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "/".join("nan" for _ in q)
    return "/".join(f.format(v) for v in np.percentile(x, q))


def pct(m):
    m = np.asarray(m)
    return 100 * m.mean() if m.size else np.nan


def load(name):
    z = np.load(f"{C}/{name}.npz")
    return {k: z[k] for k in z.files}


def seg_mask(fr, names):
    m = np.zeros(len(fr), bool)
    for s in names:
        a, b = SEG[s]
        m |= (fr >= a) & (fr < b)
    return m


# ------------------------------------------------------------------ data
rx, rg = load("ref_X2"), load("ref_G1")
GM, GMm = load("raw_GM"), load("mj_GM")
n = len(GMm["lean"])
for k in list(GM):
    if GM[k].ndim and len(GM[k]) == len(GM["frame"]) and k not in ("ref_q", "ref_root"):
        GM[k] = GM[k][:n]
fr = GM["frame"].astype(int)
st = GM["kstep"] >= 30
hcon = GMm["fd"][:, 0, :] < 0.005  # hand capsule - floor (mj_geomDistance) < 5 mm
anyh, both = hcon.any(1), hcon.all(1)
fn = np.nansum(np.clip(GMm["f_nnls"][..., 2], 0, None), 1)
fn_l = np.nan_to_num(np.clip(GMm["f_nnls"][:, 0, 2], 0, None))
fn_r = np.nan_to_num(np.clip(GMm["f_nnls"][:, 1, 2], 0, None))
fl = np.nansum(GMm["f_lsq"][..., 2], 1)
tau = GMm["tau_m"]
wq = GMm["q"][:, 13]
wa = GM["act"][:, 13]
ok_next = (GM["dones"] == 0) & GM["same_next"] & (fr + 1 < 325)

say(f"== validation (GM, late 40 %, in-clip rows: {n})")
dh = np.abs(GM["hz"].min(1) - GMm["fd"][:, 0, :].min(1))
say(f"  hand-floor distance: analytic capsule lowest point (stage A, from the critic obs) vs mj_geomDistance on the bias-fitted "
    f"MJCF state: |diff| p50 {1000*np.median(dh):.3f} p99 {1000*np.percentile(dh, 99):.3f} mm")
say(f"  floor: foot lowest point cm p1/50/99 {P(GM['fz'].min(1), (1, 50, 99), '{:.2f}', 100)}")
bz = load("bias_GM")
say(f"  bias fit: FK body-pos residual after the fit p50 {1000*np.median(bz['post_pos']):.3f} p99 {1000*np.percentile(bz['post_pos'], 99):.3f} mm "
    f"(before {1000*np.median(bz['pre_pos']):.1f}); |b| p50 {np.degrees(np.median(np.abs(bz['bias']))):.2f} deg")
TG = terms(GM, GMm, "x2", X2REF, n, "c")
r = TG["resid"][ok_next]
kq = np.round(-r / 0.01)
say(f"  reward rebuild (6 tracking terms + action rate + joint limits; body velocities = COM velocities of the post-step state): "
    f"residual = dataset reward - rebuild on {ok_next.sum()} non-terminal rows: share within 1e-3 of -0.01 k (k = undesired-contact "
    f"bodies x 0.5 x dt) {100*np.mean(np.abs(r + 0.01*kq) < 1e-3):.2f}%; |r + 0.01 k| p50/p99 {np.median(np.abs(r + 0.01*kq)):.1e}/"
    f"{np.percentile(np.abs(r + 0.01*kq), 99):.1e}; k distribution " + ", ".join(f"{int(a)}: {100*b/len(kq):.1f}%" for a, b in zip(*np.unique(kq, return_counts=True))))
TGo = terms(GM, GMm, "x2", X2REF, n, "o")
ro = TGo["resid"][ok_next]
say(f"     (with body-origin velocities instead: quantised share {100*np.mean(np.abs(ro + 0.01*np.round(-ro/0.01)) < 1e-3):.1f}% -> IsaacSim uses COM velocities)")

# ------------------------------------------------------------------ (1) per 5-frame bins
say("\n== (1) GM per 5-frame bin over the two stoops (late 40 %, settled rows: >= 30 steps since reset); ref = reference clip")
say("  bins   n    | lean p10/50/90  ref | hands<5mm any/both L R | hand low z cm p50 (ref) | waist q deg p50 | a_wp at bound % | "
    "cmd Nm p50 | |cmd|>24 % | static p50 | ID p50 | hand Fz NNLS p50/p90 N | CoM-feet hull cm p50 | CoM ahead of toes %")
for a in list(range(0, 105, 5)) + list(range(210, 325, 5)):
    m = st & (fr >= a) & (fr < a + 5)
    if m.sum() < 50:
        continue
    say(f"  {a:3d}-{a+4:3d} {m.sum():5d} | {P(GMm['lean'][m], f='{:3.0f}')} {np.mean(rx['lean'][a:a+5]):4.0f} | "
        f"{pct(anyh[m]):3.0f}/{pct(both[m]):3.0f} {pct(hcon[m, 0]):3.0f} {pct(hcon[m, 1]):3.0f} | "
        f"{100*np.median(GMm['fd'][m, 0, :].min(1)):5.1f} ({100*np.mean(rx['hz'][a:a+5].min(1)):4.1f}) | "
        f"{np.degrees(np.median(wq[m])):5.1f} | {pct(wa[m] <= -0.63):4.0f} | {np.median(tau[m, 13]):6.1f} | {pct(np.abs(tau[m, 13]) > 24):4.0f} | "
        f"{np.median(GMm['static_u'][m, 1]):6.1f} | {np.nanmedian(GMm['id_u'][m, 1]):6.1f} | {P(fn[m], (50, 90), '{:.0f}')} | "
        f"{100*np.median(GMm['hullF'][m]):5.1f} | {pct(GMm['com_fwd'][m] > 0):4.0f}")

# ------------------------------------------------------------------ segment summary
say("\n== GM by segment (settled rows)")
L_ = ["pelvis_hip", "left_hip_roll", "left_knee", "left_ankle", "right_hip_roll", "right_knee", "right_ankle", "torso", "left_shoulder",
      "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
FC = list(GMm["fcats"])
CATS = list(GMm["cats"])
for s in SEG:
    m = st & seg_mask(fr, [s])
    a, b = SEG[s]
    say(f"-- {s} frames {a}-{b-1}: n {m.sum()}")
    say(f"   lean p10/50/90 {P(GMm['lean'][m])} deg (ref p50 {np.median(rx['lean'][a:b]):.1f}, range {rx['lean'][a:b].min():.0f}-{rx['lean'][a:b].max():.0f}); "
        f"lean - ref(f) p10/50/90 {P(GMm['lean'][m] - rx['lean'][fr[m]])}")
    say(f"   hands < 5 mm from the floor any/both/L/R {pct(anyh[m]):.1f}/{pct(both[m]):.1f}/{pct(hcon[m,0]):.1f}/{pct(hcon[m,1]):.1f}%; "
        f"hand low z cm p10/50/90 {P(GMm['fd'][m,0,:].min(1), scale=100)} (ref {100*np.median(rx['hz'][a:b].min(1)):.1f}); "
        f"penetration (< 0) any {pct((GMm['fd'][m,0,:] < 0).any(1)):.0f}%, depth p1 {100*np.percentile(GMm['fd'][m,0,:].min(1), 1):.2f} cm")
    say("   other geoms < 5 mm from the floor (% rows): " + ", ".join(f"{c} {pct((GMm['fd'][m, i, :] < 0.005).any(1)):.1f}" for i, c in enumerate(FC) if c != "hand"))
    sc = GMm["sc_min"][m]
    say("   self contacts < 5 mm (% rows): " + ", ".join(f"{c} {pct(np.isfinite(sc[:, i])):.1f}" for i, c in enumerate(CATS) if pct(np.isfinite(sc[:, i])) >= 0.1))
    say(f"   pelvis z cm p50 {100*np.median(GM['pp'][m,2]):.1f} (ref {100*np.median(rx['pelz'][a:b]):.1f}); CoM - feet hull margin cm "
        f"p10/50/90 {P(GMm['hullF'][m], scale=100)} (ref {100*np.median(rx['hull'][a:b]):.1f}), with planted hands {P(GMm['hullFH'][m], scale=100)}; "
        f"CoM ahead of the toe line {pct(GMm['com_fwd'][m] > 0):.1f}% (by p50 {100*np.median(GMm['com_fwd'][m]):.1f} cm)")
    e = TG["e_body"][m]
    say(f"   tracking error (post-step): hands cm p50 {P(e[:, [10, 13]].mean(1), (50,), '{:.1f}', 100)}, elbows {P(e[:, [9, 12]].mean(1), (50,), '{:.1f}', 100)}, "
        f"shoulders {P(e[:, [8, 11]].mean(1), (50,), '{:.1f}', 100)}, pelvis {P(e[:, 0], (50,), '{:.1f}', 100)}, feet {P(e[:, [3, 6]].mean(1), (50,), '{:.1f}', 100)}; "
        f"torso pos {P(TG['e_gpos'][m], (50,), '{:.1f}', 100)} cm, torso ori {P(TG['e_gori'][m], (50,), '{:.1f}')} deg")

# ------------------------------------------------------------------ per-stoop episodes (light rows, late 40 %)
say("\n== (1b) GM per stoop, whole-stoop episodes (late 40 %; reset >= 30 steps before the stoop starts)")
Lg = load("light_GM")
late = Lg["gs"] >= Lg["gs_q60"]
for k in list(Lg):
    if isinstance(Lg[k], np.ndarray) and Lg[k].ndim and len(Lg[k]) == len(late) and k not in ("ref_q", "ref_root"):
        Lg[k] = Lg[k][late]
lfr, leid, lks = Lg["frame"].astype(int), Lg["eid"], Lg["kstep"]
lcon = Lg["hz"] < 0.005
order = np.lexsort((lfr, leid))
ue, starts = np.unique(leid[order], return_index=True)
ends = np.r_[starts[1:], len(order)]
ref_near = rx["hz"].min(1) < 0.05
for name, (a, b, ra, rb) in {"stoop1": (0, 105, 60, 105), "stoop2": (210, 325, 285, 325)}.items():
    refnf = np.flatnonzero(ref_near[a:b]) + a
    rl = rx["lean"]
    ref_up60 = a + np.flatnonzero((rl[a:b] < 60) & (np.arange(a, b) > np.argmax(rl[a:b]) + a))[0]
    rows = []
    for e, s0, s1 in zip(ue, starts, ends):
        idx = order[s0:s1]
        f_ = lfr[idx]
        if not (f_.min() <= a and lks[idx][f_ == a].size and lks[idx][f_ == a][0] >= 30):
            continue
        sel = idx[(f_ >= a) & (f_ < b)]
        ff = lfr[sel]
        if len(ff) < 2 or np.any(np.diff(ff) != 1):
            continue
        complete = ff.max() == b - 1
        term = Lg["bad"][sel].any()
        c = lcon[sel].any(1)
        cb = lcon[sel].all(1)
        cf = ff[c]
        run = longest = 0
        for x in c:
            run = run + 1 if x else 0
            longest = max(longest, run)
        ln = Lg["lean"][sel]
        pk = np.argmax(ln)
        up = np.flatnonzero((ln < 60) & (np.arange(len(ln)) > pk))
        rows.append(dict(complete=complete, term=term, tframe=ff[-1] if term else -1, ncon=c.sum(), nboth=cb.sum(), longest=longest,
                         first=cf.min() if len(cf) else -1, last=cf.max() if len(cf) else -1, up60=ff[up[0]] if len(up) else -1,
                         lean_lift=ln[np.flatnonzero(c)[-1]] if c.any() else np.nan, peak=ln.max(),
                         rise_con=c[ff >= ra].mean() if (ff >= ra).any() else np.nan))
    R_ = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    cm = R_["complete"]
    say(f"-- {name} frames {a}-{b-1} ({(b-a)*0.02:.2f} s): {len(rows)} stoops started settled; completed {pct(cm):.1f}%, "
        f"terminated inside {pct(R_['term']):.1f}% (term frames p10/50/90 {P(R_['tframe'][R_['term']], f='{:.0f}')})")
    say(f"   reference: hands within 5 cm of the floor frames {refnf.min()}-{refnf.max()} ({len(refnf)} frames = {0.02*len(refnf):.2f} s); "
        f"ref lean back below 60 deg at frame {ref_up60}; ref peak lean {rl[a:b].max():.0f}")
    c_ = R_
    say(f"   completed stoops: hand contact (<5 mm) any {P(c_['ncon'][cm]*0.02, f='{:.2f}')} s, both {P(c_['nboth'][cm]*0.02, f='{:.2f}')} s, "
        f"longest continuous any {P(c_['longest'][cm]*0.02, f='{:.2f}')} s; stoops with no contact {pct(c_['ncon'][cm] == 0):.1f}%")
    hc = cm & (c_["ncon"] > 0)
    say(f"   first contact frame p10/50/90 {P(c_['first'][hc], f='{:.0f}')}, last contact (lift-off) frame {P(c_['last'][hc], f='{:.0f}')} "
        f"(ref near-floor ends {refnf.max()}), lean at lift-off {P(c_['lean_lift'][hc], f='{:.0f}')} deg; contact share in the rise frames {ra}-{rb-1} "
        f"{P(100*c_['rise_con'][cm], f='{:.0f}')}%; hands still down in the last 5 frames of the rise {pct(c_['last'][cm] >= b - 5):.1f}%")
    ok_up = cm & (c_["up60"] >= 0)
    say(f"   lean back below 60 deg at frame p10/50/90 {P(c_['up60'][ok_up], f='{:.0f}')} (ref {ref_up60}; lag p50 {np.median(c_['up60'][ok_up]) - ref_up60:+.0f} frames); "
        f"never below 60 in the stoop {pct(c_['up60'][cm] < 0):.1f}%; peak lean p10/50/90 {P(c_['peak'][cm])} (ref {rl[a:b].max():.0f})")

# ------------------------------------------------------------------ (2) waist / hand load
say("\n== (2) GM waist pitch and hand load (settled rows, ID valid), kp 40 / kd 5, effort 48, target bound +-0.64 rad")
upm = 19.7 * 9.81
for s in ("hold1", "rise1", "hold2", "rise2", "desc1", "desc2"):
    m = st & seg_mask(fr, [s]) & (GMm["id_valid"] == 1)
    off = wq < 0.305
    mc, mn, ms = m & anyh & off, m & ~anyh & off, m & ~off
    say(f"-- {s}: n {m.sum()}, hand contact {pct(anyh[m]):.0f}%, waist q deg p10/50/90 {P(np.degrees(wq[m]))} (stop 18.0), at stop (q >= 0.305) {pct(~off[m]):.1f}%")
    say(f"   target (default + b + a) deg p10/50/90 {P(np.degrees(wa[m] + GMm['q'][m, 13] - GM['qo'][m, 13]))}; action on the -0.64 bound {pct(wa[m] <= -0.63):.1f}%")
    say(f"   commanded Nm p10/50/90 {P(tau[m, 13])}; |cmd| > 24: {pct(np.abs(tau[m, 13]) > 24):.1f}%, > 36: {pct(np.abs(tau[m, 13]) > 36):.1f}%, "
        f">= 0.97 x PD ceiling 40(0.64 + q_obs): {pct(np.abs(tau[m, 13]) >= 0.97 * 40 * (0.64 + GM['qo'][m, 13])):.1f}%; at 48: {pct(np.abs(tau[m, 13]) >= 47.5):.1f}%")
    say(f"   demand without contact: static p10/50/90 {P(GMm['static_u'][m, 1])}, interval ID {P(GMm['id_u'][m, 1])} Nm")
    say(f"   [contact, off stop] n {mc.sum()}: ID - cmd p10/50/90 {P(GMm['id_u'][mc, 1] - tau[mc, 13])}, static - cmd {P(GMm['static_u'][mc, 1] - tau[mc, 13])}")
    say(f"   [no contact, off stop] n {mn.sum()}: ID - cmd {P(GMm['id_u'][mn, 1] - tau[mn, 13])}, static - cmd {P(GMm['static_u'][mn, 1] - tau[mn, 13])}")
    lev = np.nanmean(np.where(hcon, GMm["lever"], np.nan), 1)
    fw = (GMm["id_u"][:, 1] - tau[:, 13]) / lev
    say(f"   implied hand-floor force (contact rows, off stop): NNLS Fz sum p10/50/90 {P(fn[mc], f='{:.0f}')} N (L {P(fn_l[mc], (50,), '{:.0f}')} / R "
        f"{P(fn_r[mc], (50,), '{:.0f}')}), LSQ {P(fl[mc], f='{:.0f}')} N, waist-only (ID - cmd)/lever {P(fw[mc], f='{:.0f}')} N "
        f"(lever p50 {100*np.nanmedian(lev[mc]):.1f} cm); share of body weight (412 N) p50 {100*np.median(fn[mc])/412:.0f}%")
    say(f"   fit (weighted RMS, 17 upper-body dofs): no force {P(GMm['res0'][mc], (50, 90), '{:.2f}')} -> LSQ {P(GMm['res_lsq'][mc], (50, 90), '{:.2f}')} "
        f"-> NNLS {P(GMm['res_nnls'][mc], (50, 90), '{:.2f}')}; no-contact rows res0 {P(GMm['res0'][mn], (50, 90), '{:.2f}')}")
    wr = [20, 21, 27, 28]
    say(f"   wrist p/r commanded at the 2.2 Nm clip {pct(np.abs(tau[m][:, wr]) >= 2.15):.0f}% of joint-rows; elbow |cmd| p50/p95 {P(np.abs(tau[m][:, [18, 25]]), (50, 95))} (24); "
        f"shoulder pitch {P(np.abs(tau[m][:, [15, 22]]), (50, 95))} (36)")
say("  waist-pitch load share in the holds (contact rows, off stop): hands' moment = static demand - commanded")
for s in ("hold1", "hold2"):
    m = st & seg_mask(fr, [s]) & anyh & (wq < 0.305) & (GMm["id_valid"] == 1)
    sh = (GMm["static_u"][m, 1] - tau[m, 13]) / GMm["static_u"][m, 1]
    say(f"   {s}: hands carry p10/50/90 {P(100*sh, f='{:.0f}')}% of the static waist moment; motor {P(100*(1-sh), f='{:.0f}')}%")

# ------------------------------------------------------------------ per-stoop force / time
say("\n== hand force per completed stoop (rows of whole stoops present in the raw set)")
eid = GM["eid"]
for name, (a, b) in {"stoop1": (0, 105), "stoop2": (210, 325)}.items():
    imp, pk, dur = [], [], []
    for e in np.unique(eid):
        k = np.flatnonzero((eid == e) & (fr >= a) & (fr < b))
        if len(k) != b - a or GM["kstep"][k[0]] < 30:
            continue
        imp.append(np.nansum(fn[k]) * 0.02)
        pk.append(np.percentile(fn[k], 90))
        dur.append(anyh[k].sum() * 0.02)
    say(f"  {name}: {len(imp)} stoops; hand-force impulse p10/50/90 {P(imp, f='{:.0f}')} N s, per-stoop p90 force {P(pk, f='{:.0f}')} N, "
        f"time with a hand down {P(dur, f='{:.2f}')} s")

# ------------------------------------------------------------------ (3) reward decomposition by strategy
say("\n== (3) reward per step by strategy (rebuilt terms, weighted: dt x w x r; 'undes' = dataset reward - rebuild = -0.01 x bodies "
    "with undesired contact); holds = frames 30-59, 255-284, settled, non-terminal rows")
sets = []
hold = st & seg_mask(fr, ["hold1", "hold2"]) & ok_next
rise = st & seg_mask(fr, ["rise1", "rise2"]) & ok_next
sets.append(("X2 GM holds, hands down", GM, GMm, TG, hold & anyh, "x2"))
sets.append(("X2 GM holds, no hand down", GM, GMm, TG, hold & ~anyh, "x2"))
sets.append(("X2 GM rises, hands down", GM, GMm, TG, rise & anyh, "x2"))
sets.append(("X2 GM rises, no hand down", GM, GMm, TG, rise & ~anyh, "x2"))


def prep(raw, mjn, rb, ref):
    z, mj = load(raw), load(mjn)
    nn = len(mj["lean"])
    t = terms(z, mj, rb, ref, nn, "c")
    f_ = z["frame"][:nn].astype(int)
    okn = (z["dones"][:nn] == 0) & z["same_next"][:nn] & (f_ + 1 < 325) & (z["kstep"][:nn] >= 30)
    return z, mj, t, f_, okn


W, Wm, TW, fW, okW = prep("raw_W48", "mj_W48", "x2", X2REF)
hW = Wm["fd"][:, 0, :] < 0.005
sets.append(("X2 W48 holds (same ref, hand penalty)", W, Wm, TW, okW & seg_mask(fW, ["hold1", "hold2"]) & ~hW.any(1), "x2"))
sets.append(("X2 W48 rises", W, Wm, TW, okW & seg_mask(fW, ["rise1", "rise2"]), "x2"))
G, Gm, TGg, fG, okG = prep("raw_G1", "mj_G1", "g1", G1REF)
sets.append(("G1 late holds (shallow)", G, Gm, TGg, okG & seg_mask(fG, ["hold1", "hold2"]), "g1"))
sets.append(("G1 late rises", G, Gm, TGg, okG & seg_mask(fG, ["rise1", "rise2"]), "g1"))
try:
    E, Em, TE, fE, okE = prep("raw_G1_3000_5919", "mj_G1_3000_5919", "g1", G1REF)
    sets.append(("G1 it 3000-5919 holds, lean >= 75", E, Em, TE, okE & seg_mask(fE, ["hold1", "hold2"]) & (Em["lean"] >= 75), "g1"))
    sets.append(("G1 it 3000-5919 holds, lean < 60", E, Em, TE, okE & seg_mask(fE, ["hold1", "hold2"]) & (Em["lean"] < 60), "g1"))
except FileNotFoundError:
    E = None
say(f"  {'set':40s} {'n':>6s} {'lean':>5s} {'handz':>6s} | {'gpos':>6s} {'gori':>6s} {'bpos':>6s} {'bori':>6s} {'lin':>6s} {'ang':>6s} | "
    f"{'track':>6s} {'arate':>7s} {'limit':>7s} {'undes':>7s} | {'total':>6s} {'data':>6s} | undes>0 % | err: torso cm / deg, hands cm, body cm, body-ori deg")
for lab, z, mj, t, m, rb in sets:
    if m.sum() == 0:
        continue
    wv = {k: 0.02 * w_ * t[k][m].mean() for k, w_ in (("gpos", 1), ("gori", .5), ("bpos", 2), ("bori", 1), ("lin", 1), ("ang", 1))}
    ar = -0.02 * t["arate"][m].mean()
    li = -2.0 * t["lim"][m].mean()
    un = t["resid"][m].mean()
    tot = sum(wv.values()) + ar + li + un
    hz_ = mj["fd"][m, 0, :].min(1)
    e = t["e_body"][m]
    say(f"  {lab:40s} {m.sum():6d} {np.median(mj['lean'][m]):5.1f} {100*np.median(hz_):6.1f} | " + " ".join(f"{wv[k]:6.4f}" for k in wv)
        + f" | {sum(wv.values()):6.4f} {ar:7.4f} {li:7.4f} {un:7.4f} | {tot:6.4f} {z['rew'][:len(mj['lean'])][m].mean():6.4f} | "
        f"{pct(t['resid'][m] < -0.005):5.1f} | {100*np.median(t['e_gpos'][m]):4.1f} / {np.median(t['e_gori'][m]):4.1f}, "
        f"{100*np.median(e[:, [10, 13]].mean(1)):4.1f}, {100*np.median(e.mean(1)):4.1f}, {np.median(t['e_bori'][m].mean(1)):4.1f}")
say("  (max per step: tracking 0.02 x 6.5 = 0.130)")

# undesired-contact sources in GM holds
m = hold
k_ = np.round(-TG["resid"] / 0.01)
say("\n  GM holds: undesired-contact count k (residual) vs geometry: share of rows with k >= 1 "
    f"{pct(k_[m] >= 1):.1f}%; among k >= 1 rows: forearm-floor < 5 mm {pct((GMm['fd'][m & (k_ >= 1), 1, :] < 0.005).any(1)):.0f}%, "
    f"knee/shin-floor {pct((GMm['fd'][m & (k_ >= 1), 3, :] < 0.005).any(1)):.0f}%, any self contact "
    f"{pct(np.isfinite(GMm['sc_min'][m & (k_ >= 1)][:, :12]).any(1)):.0f}%; among k = 0 rows: forearm-floor "
    f"{pct((GMm['fd'][m & (k_ == 0), 1, :] < 0.005).any(1)):.0f}%, self contact {pct(np.isfinite(GMm['sc_min'][m & (k_ == 0)][:, :12]).any(1)):.0f}%")

# ------------------------------------------------------------------ reward vs lean landscape
say("\n== reward landscape in the holds by trunk lean (settled non-terminal rows): per-step tracking reward (weighted sum), body-pos term, "
    "hand error, undesired, hazard (bad tracking per 100 steps over all hold rows of the bin)")
for lab, z, mj, t, f_, okn, rb in (("X2 GM", GM, GMm, TG, fr, hold, "x2"), ("X2 W48", W, Wm, TW, fW, okW & seg_mask(fW, ["hold1", "hold2"]), "x2"),
                                   ("G1 late", G, Gm, TGg, fG, okG & seg_mask(fG, ["hold1", "hold2"]), "g1")) + (
        (("G1 it 3000-5919", E, Em, TE, fE, okE & seg_mask(fE, ["hold1", "hold2"]), "g1"),) if E is not None else ()):
    allh = seg_mask(f_, ["hold1", "hold2"]) & (z["kstep"][:len(mj["lean"])] >= 30)
    hz_ = mj["fd"][:, 0, :].min(1)
    say(f"  {lab}")
    for lo, hi in ((30, 45), (45, 55), (55, 65), (65, 75), (75, 85), (85, 95), (95, 130)):
        mm = okn & (mj["lean"] >= lo) & (mj["lean"] < hi)
        ma = allh & (mj["lean"] >= lo) & (mj["lean"] < hi)
        if mm.sum() < 100:
            continue
        say(f"    lean {lo:3d}-{hi:3d}: n {mm.sum():6d} ({pct(mm[okn]):4.1f}%) track {t['track'][mm].mean():.4f} (bpos {0.04*t['bpos'][mm].mean():.4f}, "
            f"gori {0.01*t['gori'][mm].mean():.4f}, bori {0.02*t['bori'][mm].mean():.4f}) arate {-0.02*t['arate'][mm].mean():.4f} undes {t['resid'][mm].mean():.4f} | "
            f"hands cm: z p50 {100*np.median(hz_[mm]):5.1f}, err p50 {100*np.median(t['e_body'][mm][:, [10, 13]].mean(1)):5.1f} | pelvis z {100*np.median(z['pp'][:len(mj['lean'])][mm, 2]):5.1f} | "
            f"CoM-feet margin p50 {100*np.median(mj['hullF'][mm]):5.1f} cm, ahead of toes {pct(mj['com_fwd'][mm] > 0):4.1f}% | "
            f"hazard {100*z['bad'][:len(mj['lean'])][ma].mean():5.2f}")

# ------------------------------------------------------------------ reach slack in teacher states
say("\n== reach: straight-arm reach from the shoulder-roll origin vs its height (teacher holds, settled); slack > 0: a straight arm "
    "hanging down reaches the floor")


def reach(xml, hand, cap):
    spec = mujoco.MjSpec.from_file(xml)
    g = spec.worldbody.add_geom()
    g.name = "floor"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [6, 6, 0.1]
    m = spec.compile()
    d = mujoco.MjData(m)
    ej = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_elbow_joint")
    hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"left_{hand}")
    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_roll_link")
    best = 0
    for qe in np.linspace(m.jnt_range[ej, 0], m.jnt_range[ej, 1], 300):
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[m.jnt_qposadr[ej]] = qe
        mujoco.mj_kinematics(m, d)
        Rb = d.xmat[hb].reshape(3, 3)
        best = max(best, max(np.linalg.norm(d.xpos[hb] + Rb @ e - d.xpos[sb]) for e in cap[:2]) + cap[2])
    return best


RX = reach(f"{REPO}/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml", "wrist_roll_link", (np.array([0, 0, -0.08]), np.array([0, 0, -0.14]), 0.044))
RG = reach(f"{REPO}/src/holosoma/holosoma/data/robots/g1/g1_29dof.xml", "wrist_yaw_link", (np.array([0.05, 0, 0]), np.array([0.10, 0, 0]), 0.05))
say(f"  straight reach from the shoulder-roll origin: X2 {100*RX:.1f} cm, G1 {100*RG:.1f} cm")
for lab, z, mj, f_, okn, Rr in (("X2 GM", GM, GMm, fr, hold, RX), ("X2 W48", W, Wm, fW, okW & seg_mask(fW, ["hold1", "hold2"]), RX),
                                ("G1 late", G, Gm, fG, okG & seg_mask(fG, ["hold1", "hold2"]), RG)) + (
        (("G1 it 3000-5919", E, Em, fE, okE & seg_mask(fE, ["hold1", "hold2"]), RG),) if E is not None else ()):
    for lo, hi in ((30, 60), (60, 75), (75, 90), (90, 130)):
        mm = okn & (mj["lean"] >= lo) & (mj["lean"] < hi)
        if mm.sum() < 100:
            continue
        sl = Rr - mj["shz"][mm].mean(1)
        say(f"  {lab:16s} lean {lo:3d}-{hi:3d}: n {mm.sum():6d} shoulder z cm p50 {100*np.median(mj['shz'][mm].mean(1)):5.1f} slack p10/50/90 {P(sl, scale=100)} cm, "
            f"hand low z p50 {100*np.median(mj['fd'][mm, 0, :].min(1)):5.1f} cm, pelvis z {100*np.median(z['pp'][:len(mj['lean'])][mm, 2]):5.1f}")
for nm_, ref_, Rr in (("X2 ref", rx, RX), ("G1 ref", rg, RG)):
    for s in ("hold1", "hold2"):
        a, b = SEG[s]
        say(f"  {nm_} {s}: lean {np.median(ref_['lean'][a:b]):.0f}, shoulder z {100*np.median(ref_['shz'][a:b]):.1f} cm (pitch origin), "
            f"slack ~ {100*(Rr - np.median(ref_['shz'][a:b])):.1f} cm, hand low z {100*np.median(ref_['hz'][a:b].min(1)):.1f} cm, pelvis z "
            f"{100*np.median(ref_['pelz'][a:b]):.1f}, CoM-feet margin {100*np.median(ref_['hull'][a:b]):.1f} cm")

# ------------------------------------------------------------------ termination causes in holds
say("\n== bad-tracking terminations in the holds: which criterion is over its threshold at the terminal (final, pre-reset) state")


def causes(lab, z, mj, t, f_, msk, rb):
    nn = len(mj["lean"])
    bad = (z["bad"][:nn] > 0) & msk
    if bad.sum() == 0:
        return
    e = t["e_body"]
    mo = np.load(X2REF if rb == "x2" else G1REF)
    bn = list(mo["body_names"])
    RTq = mo["body_quat_w"][:, bn.index("torso_link")]
    from rewterms import qmat
    RT = qmat(RTq.astype(np.float64))
    fn_ = np.minimum(f_ + 1, len(RT) - 1)
    pg = np.abs(RT[fn_, 2, 2] - z["nRt"][:nn, 2, 2])
    c_anchor = t["e_gpos"] > 0.5
    c_ori = pg > 0.8
    c_wr = (e[:, [10, 13]] > 0.25).any(1)
    c_an = (e[:, [3, 6]] > 0.25).any(1)
    none = ~(c_anchor | c_ori | c_wr | c_an)
    say(f"  {lab}: n {bad.sum()} terminal rows; over threshold: wrist pos > 0.25 m {pct(c_wr[bad]):.0f}%, ankle {pct(c_an[bad]):.0f}%, "
        f"anchor pos > 0.5 {pct(c_anchor[bad]):.0f}%, projected gravity > 0.8 {pct(c_ori[bad]):.0f}%, none {pct(none[bad]):.0f}%; "
        f"terminal lean p50 {np.median(mj['lean'][bad]):.0f}, wrist err p50 {100*np.median(e[bad][:, [10, 13]].max(1)):.0f} cm")
    nb = msk & ~(z["bad"][:nn] > 0) & (z["kstep"][:nn] >= 30)
    say(f"     non-terminal settled rows of the same set: wrist err p50/p90/p99 {P(e[nb][:, [10, 13]].max(1), (50, 90, 99), '{:.0f}', 100)} cm, "
        f"projected-gravity diff p99 {np.percentile(pg[nb], 99):.2f}")


causes("X2 GM holds", GM, GMm, TG, fr, seg_mask(fr, ["hold1", "hold2"]), "x2")
causes("X2 GM rises", GM, GMm, TG, fr, seg_mask(fr, ["rise1", "rise2"]), "x2")
causes("G1 late holds", G, Gm, TGg, fG, seg_mask(fG, ["hold1", "hold2"]), "g1")
if E is not None:
    causes("G1 it 3000-5919 holds", E, Em, TE, fE, seg_mask(fE, ["hold1", "hold2"]), "g1")
causes("X2 W48 holds", W, Wm, TW, fW, seg_mask(fW, ["hold1", "hold2"]), "x2")

open(f"{D}/out_analyze.txt", "w").write("\n".join(OUT) + "\n")
np.savez(f"{C}/terms_GM.npz", **{k: v for k, v in TG.items() if isinstance(v, np.ndarray)})
