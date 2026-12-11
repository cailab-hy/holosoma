#!/usr/bin/env python3
"""Stage 3 (numpy): summaries for THX (hands on thighs) and the CAP / W48 comparison.  usage: python -B analyze.py DIR"""
import sys

import numpy as np

D = sys.argv[1]
T = 325
SEGS = {"desc1": (0, 30), "hold1": (30, 60), "rise1": (60, 105), "carry": (105, 210), "desc2": (210, 255),
        "hold2": (255, 285), "rise2": (285, 325)}
HR = ["hold1", "rise1", "hold2", "rise2"]
NAMES = ["L_hip_p", "L_hip_r", "L_hip_y", "L_knee", "L_ank_p", "L_ank_r", "R_hip_p", "R_hip_r", "R_hip_y", "R_knee", "R_ank_p",
         "R_ank_r", "w_yaw", "w_pitch", "w_roll", "L_sh_p", "L_sh_r", "L_sh_y", "L_elb", "L_wr_y", "L_wr_p", "L_wr_r",
         "R_sh_p", "R_sh_r", "R_sh_y", "R_elb", "R_wr_y", "R_wr_p", "R_wr_r"]
EFF = np.array([118, 118, 118, 118, 36, 24] * 2 + [118, 24, 24] + [36, 36, 24, 24, 24, 2.2, 2.2] * 2, float)
UPI = {j: j - 12 for j in range(12, 29)}
KNEE_Z = -0.1831


def P(x, p=(10, 50, 90), f="{:.1f}"):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return "/".join(f.format(v) for v in np.percentile(x, p)) if len(x) else "n/a"


def load(tag):
    r = np.load(f"{D}/cache/raw_{tag}.npz")
    m = np.load(f"{D}/cache/mj_{tag}.npz")
    o = {k: r[k] for k in ("frame", "eid", "kstep", "start_frame", "dones", "bad", "mend", "tout", "same_next", "ref_q", "act", "qd")}
    o.update({k: m[k] for k in m.files})
    o["settled"] = o["kstep"] >= 30
    return o


def segmask(o, s):
    a, b = SEGS[s]
    return o["settled"] & (o["frame"] >= a) & (o["frame"] < b)


def contact_phases(o):
    rd = o["ref_d_thigh"].min(1)
    inc = rd < 0.005
    edges = np.flatnonzero(np.diff(np.r_[0, inc.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def main():
    X = load("THX")
    out = []
    pr = lambda *a: out.append(" ".join(str(x) for x in a))  # noqa: E731
    fr = X["frame"]
    # ---------------- validation
    pr("== validation (THX, late 40%, in-clip rows:", len(fr), ")")
    pr(f"  FK (bias-fitted joints) torso pose vs stage-1 reconstruction: max {np.nanmax(X['fk_err_torso']):.1e};"
       f" tracked bodies in torso frame vs critic obs: p50 {1000*np.nanmedian(X['fk_err_body']):.3f} p99 {1000*np.nanpercentile(X['fk_err_body'], 99):.3f}"
       f" max {1000*np.nanmax(X['fk_err_body']):.3f} mm (all rows, incl. rows not used in the fit)")
    ph = contact_phases(X)
    pr("  reference hand-on-thigh phases (min gap < 5 mm):", ph, "; ref gap in phases p50/max",
       P(1000 * np.concatenate([X["ref_d_thigh"][a:b].min(1) for a, b in ph]), (50, 100), "{:.1f}"), "mm")
    ST = {"stoop1": ph[0], "stoop2": ph[-1]}
    # ---------------- per-frame-bin table
    pr("\n== THX per 5-frame bin (settled rows: >= 30 steps since reset)")
    pr(" bin    n    | lean p10/50/90 ref | contact<5mm any/both L R | touch<=1mm any | Fn_tot(NNLS) p50/p90 N | wp cmd p50 | static p50 | ID p50 | wp@stop% | wrist p/r @2.2 %")
    for a in range(0, T, 5):
        mm = X["settled"] & (fr >= a) & (fr < a + 5)
        if mm.sum() < 50:
            continue
        dmin = np.minimum(X["d_thigh"], X["d_shin"])[mm]
        c5 = dmin < 0.005
        c1 = dmin <= 0.001
        fn = np.nansum(np.clip(X["fn_nnls"][mm], 0, None), 1)
        fn[np.isnan(X["res0"][mm])] = np.nan
        wsat = np.abs(X["tau_m"][mm][:, [20, 21, 27, 28]]) >= 2.15
        pr(f" {a:3d}-{a+4:3d} {mm.sum():6d} | {P(X['lean'][mm], f='{:4.0f}')} {X['ref_lean'][a:a+5].mean():4.0f} |"
           f" {100*c5.any(1).mean():3.0f}/{100*c5.all(1).mean():3.0f} {100*c5[:,0].mean():3.0f} {100*c5[:,1].mean():3.0f} | {100*c1.any(1).mean():3.0f} |"
           f" {P(fn, (50, 90), '{:4.0f}')} | {np.median(X['tau_m'][mm, 13]):6.1f} | {np.nanmedian(X['static_u'][mm, 1]):6.1f} |"
           f" {np.nanmedian(X['id_u'][mm, 1]):6.1f} | {100*np.mean(X['q'][mm, 13] >= 0.305):4.1f} | {100*wsat.mean():4.1f}")
    # ---------------- segment summaries
    def seg_rows(name):
        if name in SEGS:
            return segmask(X, name), SEGS[name]
        a, b = ST[name]
        return X["settled"] & (fr >= a) & (fr < b), (a, b)

    pr("\n== THX contact geometry by segment (settled rows); ref values = reference clip over the same frames")
    for name in HR + ["stoop1", "stoop2"]:
        mm, (a, b) = seg_rows(name)
        d = np.minimum(X["d_thigh"], X["d_shin"])[mm]
        c5 = d < 0.005
        pr(f"-- {name} frames {a}-{b-1}: n {mm.sum()}")
        pr(f"   lean p10/50/90 {P(X['lean'][mm])} deg (ref mean {X['ref_lean'][a:b].mean():.1f}, ref range {X['ref_lean'][a:b].min():.1f}-{X['ref_lean'][a:b].max():.1f});"
           f" lean - ref p10/50/90 {P(X['lean'][mm] - X['ref_lean'][fr[mm]])}")
        pr(f"   hand-thigh/shin gap mm L p5/50/95 {P(1000*d[:,0], (5, 50, 95))}, R {P(1000*d[:,1], (5, 50, 95))} (ref p50 L {1000*np.median(np.minimum(X['ref_d_thigh'], X['ref_d_shin'])[a:b,0]):.1f}"
           f" R {1000*np.median(np.minimum(X['ref_d_thigh'], X['ref_d_shin'])[a:b,1]):.1f});"
           f" contact <5 mm any/both/L/R {100*c5.any(1).mean():.0f}/{100*c5.all(1).mean():.0f}/{100*c5[:,0].mean():.0f}/{100*c5[:,1].mean():.0f}%;"
           f" <=1 mm both {100*(d <= 0.001).all(1).mean():.0f}%; penetration <0 any {100*(d < 0).any(1).mean():.0f}%, depth p1/p0.1/min {1000*np.percentile(d, 1):.1f}/{1000*np.percentile(d, 0.1):.1f}/{1000*d.min():.1f} mm")
        which = np.argmin(np.stack([X["d_thigh"][mm], X["d_shin"][mm], X["d_hip"][mm]], -1), -1)
        cc = c5
        pr(f"   closest leg capsule in contact rows: thigh {100*np.mean(which[cc]==0):.0f}% shin/brace {100*np.mean(which[cc]==1):.0f}% hip {100*np.mean(which[cc]==2):.0f}%;"
           f" hand within 5 mm of the other leg {100*(X['d_other'][mm] < 0.005).any(1).mean():.1f}%")
        loc = X["c_thigh_loc"][mm]
        az = np.degrees(np.arctan2(loc[..., 1], loc[..., 0]))
        az[:, 1] *= -1
        above = 100 * (loc[..., 2] - KNEE_Z)
        rl = X["ref_c_thigh_loc"][a:b]
        raz = np.degrees(np.arctan2(rl[..., 1], rl[..., 0]))
        raz[:, 1] *= -1
        rin = (np.minimum(X["ref_d_thigh"], X["ref_d_shin"])[a:b] < 0.005)
        tc = X["d_thigh"][mm] < 0.005
        pr(f"   thigh contact point (thigh-contact rows): above knee cm L {P(above[:,0][tc[:,0]])} R {P(above[:,1][tc[:,1]])} (ref {P(100*(rl[...,2]-KNEE_Z)[rin], (50,), '{:.1f}')});"
           f" azimuth (0 front, 90 outer) L {P(az[:,0][tc[:,0]], f='{:.0f}')} R {P(az[:,1][tc[:,1]], f='{:.0f}')} (ref {P(raz[rin], (50,), '{:.0f}')});"
           f" normal z {P(X['n_thigh'][mm][...,2][tc], f='{:.2f}')} (ref {P(X['ref_n_thigh'][a:b][...,2][rin], (50,), '{:.2f}')})")
        pr(f"   hand axis vs contact normal (deg, 0 = load through the wrist axes) {P(X['hand_axis_ang'][mm][tc])} (ref {P(X['ref_hand_axis_ang'][a:b][rin], (50,))})")
        q = X["q"][mm]
        rq = X["ref_q"][fr[mm]]
        pr(f"   elbow angle deg L {P(np.degrees(q[:,18]), f='{:.0f}')} R {P(np.degrees(q[:,25]), f='{:.0f}')} (ref L {np.degrees(X['ref_q'][a:b,18]).mean():.0f} R {np.degrees(X['ref_q'][a:b,25]).mean():.0f});"
           f" elbow lateral of shoulder cm L {P(100*X['elb_lat'][mm][:,0])} R {P(100*X['elb_lat'][mm][:,1])} (ref {100*X['ref_elb_lat'][a:b].mean():.1f});"
           f" hand lateral cm {P(100*X['hand_lat'][mm])} (ref {100*X['ref_hand_lat'][a:b].mean():.1f})")
        pr(f"   wrist angles deg pitch {P(np.degrees(q[:,[20,27]]), f='{:.0f}')} (ref {np.degrees(rq[:,[20,27]]).mean():.0f}, limit +-32) roll L {P(np.degrees(q[:,21]), f='{:.0f}')} R {P(np.degrees(q[:,28]), f='{:.0f}')}"
           f" (ref L {np.degrees(rq[:,21]).mean():.0f} R {np.degrees(rq[:,28]).mean():.0f}; limits L -90/+41, R -41/+90); within 2 deg of a wrist p/r limit "
           f"{100*np.mean((np.abs(np.degrees(q[:,[20,27]])) > 30)):.1f}%")
        pr(f"   head centre z cm {P(100*X['head_z'][mm])} (ref {100*X['ref_head_z'][a:b].mean():.0f}); foot lowest point cm p50/p95/p99 {P(100*X['foot_lo'][mm].max(1), (50, 95, 99))},"
           f" a foot > 1.5 cm up {100*np.mean(X['foot_lo'][mm].max(1) > 0.015):.1f}%")
        sc = X["sc_min"][mm]
        cats = list(X["cats"])
        pr("   self/floor contacts < 5 mm (% rows): " + ", ".join(f"{c} {100*np.mean(~np.isnan(sc[:, i])):.1f}" for i, c in enumerate(cats) if c not in ("hand-ownthigh",)))
    # ---------------- load sharing
    pr("\n== THX waist-pitch load sharing (holds + rises, settled, ID-valid rows)")
    for name in HR + ["stoop1", "stoop2"]:
        mm, (a, b) = seg_rows(name)
        mm = mm & (X["id_valid"] == 1)
        d = np.minimum(X["d_thigh"], X["d_shin"])[mm]
        anyc = (d < 0.005).any(1)
        stop = X["q"][mm, 13] >= 0.305
        cmd = X["tau_m"][mm, 13]
        st, idp = X["static_u"][mm, 1], X["id_u"][mm, 1]
        fn = np.nansum(np.clip(X["fn_nnls"][mm], 0, None), 1)
        fl = np.nansum(X["fn_lsq"][mm], 1)
        lev = np.nanmean(X["lever"][mm], 1)
        fv = (idp - cmd) / lev
        pr(f"-- {name}: n {mm.sum()}, hand contact (<5 mm) {100*anyc.mean():.0f}%, waist at stop (q>=0.305) {100*stop.mean():.1f}% (q>=0.31: {100*np.mean(X['q'][mm,13]>=0.31):.1f}%), q_wp p50 {np.degrees(np.median(X['q'][mm,13])):.1f} deg")
        pr(f"   waist pitch Nm: commanded (PD, clip 24) p10/50/90 {P(cmd)}, at clip (|tau|>=23.8) {100*np.mean(np.abs(cmd)>=23.8):.1f}%; static demand (no contacts) {P(st)}; interval ID {P(idp)}")
        for lab, sel in (("contact, off stop", anyc & ~stop), ("no contact, off stop", ~anyc & ~stop), ("at stop", stop)):
            if sel.sum() < 30:
                pr(f"   [{lab}] n {sel.sum()}")
                continue
            pr(f"   [{lab}] n {sel.sum()}: ID - cmd p10/50/90 {P(idp[sel]-cmd[sel])}, static - cmd {P(st[sel]-cmd[sel])} Nm")
        cs = anyc & ~stop
        pr(f"   implied total hand force (contact rows, off stop): NNLS normal sum p10/50/90 {P(fn[cs], f='{:.0f}')} N, LSQ normal sum {P(fl[cs], f='{:.0f}')} N,"
           f" waist-only vertical F = (ID-cmd)/lever {P(fv[cs], f='{:.0f}')} N (lever p50 {100*np.nanmedian(lev[cs]):.1f} cm)")
        pr(f"   fit quality (weighted RMS over 17 upper-body dofs): no force {P(X['res0'][mm][cs], (50, 90), '{:.2f}')} -> LSQ {P(X['res_lsq'][mm][cs], (50, 90), '{:.2f}')}"
           f" -> NNLS {P(X['res_nnls'][mm][cs], (50, 90), '{:.2f}')}; no-contact rows res0 {P(X['res0'][mm][~anyc & ~stop], (50, 90), '{:.2f}')}")
        tw = X["tau_hand_wrist"][mm]
        pr(f"   wrist p/r torque implied by the NNLS hand force |Nm| p50/p90 {P(np.abs(tw[cs]).reshape(-1), (50, 90), '{:.2f}')}; commanded wrist p/r |Nm| p50/p90"
           f" {P(np.abs(X['tau_m'][mm][cs][:, [20, 21, 27, 28]]).reshape(-1), (50, 90), '{:.2f}')}")
    # ---------------- arm torques
    pr("\n== THX commanded arm torques (substep mean, clipped) |tau| p50/p95 Nm and % rows at the clip (>= 0.98 effort); raw first-substep |PD| p95 (unclipped)")
    groups = [("shoulder_p (36)", [15, 22]), ("shoulder_r (36)", [16, 23]), ("shoulder_y (24)", [17, 24]), ("elbow (24)", [18, 25]),
              ("wrist_y (24)", [19, 26]), ("wrist_p (2.2)", [20, 27]), ("wrist_r (2.2)", [21, 28])]
    for name in ["stoop1", "stoop2", "carry"]:
        mm, _ = seg_rows(name)
        line = f"  {name:6s} n {mm.sum():6d} | "
        for g, js in groups:
            t = np.abs(X["tau_m"][mm][:, js])
            line += f"{g} {P(t, (50, 95), '{:.2f}')} {100*np.mean(t >= 0.98*EFF[js[0]]):.0f}% | "
        pr(line)
        raw = np.abs(X["raw0"][mm][:, [20, 21, 27, 28]])
        pr(f"         wrist p/r raw PD |tau| p50/p95/p99 {P(raw, (50, 95, 99), '{:.1f}')} Nm (clip 2.2); contact rows only: wrist p/r at clip "
           f"{100*np.mean(np.abs(X['tau_m'][mm][(np.minimum(X['d_thigh'],X['d_shin'])[mm] < 0.005).any(1)][:, [20,21,27,28]]) >= 2.15):.0f}%")
    # ---------------- per stoop (complete coverage episodes)
    pr("\n== THX per stoop, episodes covering the whole reference contact phase (all frames present, reset >= 30 steps before)")
    eid = X["eid"]
    order = np.lexsort((fr, eid))
    ue, st_ = np.unique(eid[order], return_index=True)
    en = np.r_[st_[1:], len(order)]
    for name, (a, b) in ST.items():
        rows = []
        for e0, e1 in zip(st_, en):
            idx = order[e0:e1]
            f_ = fr[idx]
            sel = idx[(f_ >= a) & (f_ < b)]
            if len(sel) != b - a or X["kstep"][sel[0]] < 30:
                continue
            rows.append(sel)
        if not rows:
            continue
        dur_any, dur_both, run_L, run_R, imp, peak, wsat, wrun, wmax, idmax, cmdmax, ended = [], [], [], [], [], [], [], [], [], [], [], []
        for sel in rows:
            d = np.minimum(X["d_thigh"], X["d_shin"])[sel] < 0.005
            dur_any.append(d.any(1).mean())
            dur_both.append(d.all(1).mean())
            for k, lst in ((0, run_L), (1, run_R)):
                x = np.r_[0, d[:, k].astype(int), 0]
                e = np.flatnonzero(np.diff(x))
                lst.append((e[1::2] - e[::2]).max() * 0.02 if len(e) else 0)
            fn = np.nansum(np.clip(X["fn_nnls"][sel], 0, None), 1)
            imp.append(np.nansum(fn) * 0.02)
            peak.append(np.nanpercentile(fn, 90) if np.isfinite(fn).any() else np.nan)
            ws = np.abs(X["tau_m"][sel][:, [20, 21, 27, 28]]) >= 2.15
            wsat.append(ws.mean())
            x = np.r_[0, ws.any(1).astype(int), 0]
            e = np.flatnonzero(np.diff(x))
            wrun.append((e[1::2] - e[::2]).max() * 0.02 if len(e) else 0)
            wmax.append(np.abs(X["tau_m"][sel][:, [20, 21, 27, 28]]).max())
            idmax.append(np.nanmin(X["static_u"][sel, 1]))
            cmdmax.append(np.abs(X["tau_m"][sel, 13]).max())
            ended.append(X["bad"][sel].max())
        A = lambda v: np.array(v, float)  # noqa: E731
        pr(f"-- {name} frames {a}-{b-1} ({(b-a)*0.02:.2f} s): {len(rows)} episodes; terminated by bad tracking inside {100*A(ended).mean():.1f}%")
        pr(f"   time with a hand < 5 mm from its leg: any p10/50/90 {P(100*A(dur_any), f='{:.0f}')}%, both {P(100*A(dur_both), f='{:.0f}')}%; longest continuous contact s L {P(A(run_L), f='{:.2f}')} R {P(A(run_R), f='{:.2f}')}")
        pr(f"   hand force (NNLS normal, both hands): impulse p10/50/90 {P(A(imp), f='{:.1f}')} N s, per-stoop 90th-percentile force {P(A(peak), f='{:.0f}')} N; mean force {P(A(imp)/((b-a)*0.02), f='{:.0f}')} N")
        pr(f"   wrist p/r at the 2.2 Nm clip: share of joint-frames p10/50/90 {P(100*A(wsat), f='{:.0f}')}%, longest run with any wrist p/r saturated {P(A(wrun), f='{:.2f}')} s")
        pr(f"   waist pitch |commanded| max per stoop p50/max {P(A(cmdmax), (50, 100), '{:.1f}')} Nm (motor 24); largest static demand without hands p10/50/90 {P(A(idmax))} Nm; frames at the 24 Nm clip p50 {np.median([np.mean(np.abs(X['tau_m'][s_, 13]) >= 23.8) for s_ in rows])*100:.1f}%")
    # ---------------- per-joint tracking error vs reference: THX vs CAP vs W48
    pr("\n== per-joint |q - q_ref| deg p50 (p90) in the holds + rises (settled rows), each dataset against its own reference")
    tags = ["THX", "CAP", "W48"]
    data = {"THX": X}
    for t in tags[1:]:
        try:
            data[t] = load(t)
        except FileNotFoundError:
            pr(f"  {t}: mj cache missing")
    grp = [("hip_pitch", [0, 6]), ("hip_roll", [1, 7]), ("hip_yaw", [2, 8]), ("knee", [3, 9]), ("ankle_pitch", [4, 10]), ("ankle_roll", [5, 11]),
           ("waist_yaw", [12]), ("waist_pitch", [13]), ("waist_roll", [14]), ("shoulder_p", [15, 22]), ("shoulder_r", [16, 23]),
           ("shoulder_y", [17, 24]), ("elbow", [18, 25]), ("wrist_y", [19, 26]), ("wrist_p", [20, 27]), ("wrist_r", [21, 28])]
    for seg in ["holds", "rises"]:
        segs = ["hold1", "hold2"] if seg == "holds" else ["rise1", "rise2"]
        pr(f"-- {seg} ({'+'.join(segs)})")
        pr("   " + f"{'joint':12s}" + "".join(f"{t:>16s}" for t in tags if t in data))
        E = {}
        for t in tags:
            if t not in data:
                continue
            o = data[t]
            mm = segmask(o, segs[0]) | segmask(o, segs[1])
            err = np.degrees(np.abs(o["q"][mm] - o["ref_q"][o["frame"][mm]]))
            E[t] = (err, np.abs(o["lean"][mm] - o["ref_lean"][o["frame"][mm]]), o["lean"][mm], o["ref_lean"][o["frame"][mm]])
        for g, js in grp:
            pr("   " + f"{g:12s}" + "".join(f"{np.median(E[t][0][:, js]):8.1f} ({np.percentile(E[t][0][:, js], 90):5.1f})" for t in E))
        pr("   " + f"{'|lean-ref|':12s}" + "".join(f"{np.median(E[t][1]):8.1f} ({np.percentile(E[t][1], 90):5.1f})" for t in E))
        pr("   " + f"{'lean / ref':12s}" + "".join(f"{np.median(E[t][2]):8.1f} /{np.median(E[t][3]):5.1f} " for t in E))
        pr("   " + f"{'all 29 mean':12s}" + "".join(f"{np.median(E[t][0].mean(1)):8.1f} ({np.percentile(E[t][0].mean(1), 90):5.1f})" for t in E))
    # CAP / W48 null test of the hand-force pipeline + their waist numbers
    pr("\n== CAP / W48 (no hand-thigh design): same pipeline, holds + rises settled rows")
    for t in tags[1:]:
        if t not in data:
            continue
        o = data[t]
        mm = (segmask(o, "hold1") | segmask(o, "hold2") | segmask(o, "rise1") | segmask(o, "rise2")) & (o["id_valid"] == 1)
        d = np.minimum(o["d_thigh"], o["d_shin"])[mm]
        anyc = (d < 0.005).any(1)
        stop = o["q"][mm, 13] >= 0.305
        sel = ~stop
        pr(f"  {t}: n {mm.sum()}, hand within 5 mm of a leg {100*anyc.mean():.1f}%, waist at stop {100*stop.mean():.1f}%; waist cmd p50 {np.median(o['tau_m'][mm,13]):.1f},"
           f" static {np.median(o['static_u'][mm,1]):.1f}, ID {np.median(o['id_u'][mm,1]):.1f} Nm; off-stop ID - cmd p10/50/90 {P(o['id_u'][mm,1][sel]-o['tau_m'][mm,13][sel])} Nm;"
           f" res0 p50 {np.nanmedian(o['res0'][mm]):.2f}; wrist p/r at clip {100*np.mean(np.abs(o['tau_m'][mm][:, [20,21,27,28]]) >= 2.15):.1f}%")
    txt = "\n".join(out)
    print(txt)
    open(f"{D}/out_analyze.txt", "w").write(txt + "\n")


main()
