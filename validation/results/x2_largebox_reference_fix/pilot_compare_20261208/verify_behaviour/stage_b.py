#!/usr/bin/env python3
"""Stage B (numpy): tables from the stage-A features + sample states for stage C (MuJoCo FK / renders).
usage: python -B stage_b.py FEAT_DIR OUT_DIR
"""
import os
import sys

import numpy as np

SEG = {"hold1": (30, 60), "rise1": (60, 105), "hold2": (255, 285), "rise2": (285, 325)}
ALLSEG = {"desc1": (0, 30), **{k: v for k, v in SEG.items() if k in ("hold1", "rise1")}, "carry": (105, 210),
          "desc2": (210, 255), "hold2": (255, 285), "rise2": (285, 325)}
WP_LIM = {"x2": 0.314, "g1": 0.52}
HEAD = {"x2": np.array([0.00835, 0.0, 0.408]), "g1": np.array([0.01, 0.0, 0.415])}
TAGS = ["BASE", "CAP", "G1S", "G1"]


def pct(x, q):
    x = x[~np.isnan(x)]
    return np.percentile(x, q) if len(x) else np.nan


def main(fd, out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    samples = {}
    for tag in TAGS:
        d = dict(np.load(f"{fd}/feat_{tag}.npz"))
        rb = str(d["robot"])
        fr, gs, sf = d["frame"], d["gs"], d["start_frame"]
        jsel = list(d["jsel"])
        J = {n: i for i, n in enumerate(jsel)}
        q, qe = d["q"], d["qerr"]
        thr = d["thr"]
        early = gs < np.quantile(gs, 0.3)
        late = gs >= np.quantile(gs, 0.6)
        arrived = sf <= fr - 30
        inclip = (fr >= 0) & (fr < 325)
        P = print
        P(f"\n################ {tag} ({rb}), thresholds pos {thr[0]} ori {thr[1]} body {thr[2]}")
        # ---------- validation
        k = d["kstep"]
        i = np.flatnonzero(inclip & (k >= 2))
        i = i[~d["dones"][i - 1].astype(bool)]
        dv = np.abs(d["e_bodymax"][i] - d["err_body_max"][i - 1])
        P(f"[valid] reconstructed body-pos error vs sim next_err_body_pos_max (prev row): |diff| p99 {np.percentile(dv, 99):.2e} m, "
          f"max {dv.max():.2e} (n={len(i)})")
        lr, lg = d["lean_rec"], d["lean_gyro"]
        lfe = 0.5 * (d["lean_feetL"] + d["lean_feetR"])
        tilt = np.maximum(d["tilt_footL"], d["tilt_footR"])
        for mode, nm in ((0, "standing-init (feet flat @ frame -1)"), (1, "reset-init (first in-clip row)")):
            for sname, (a, b) in SEG.items():
                m = inclip & arrived & (d["gyro_init"] == mode) & (fr >= a) & (fr < b)
                if m.sum() < 20:
                    continue
                df = np.abs(lg - lr)[m]
                P(f"[valid] gyro {nm:38s} {sname}: n {m.sum():6d}, |gyro-rec| p50 {np.median(df):4.1f} p90 {np.percentile(df, 90):4.1f} deg; "
                  f"steps since init p50 {np.median(d['gyro_k'][m]):.0f}; lean rec p50 {np.median(lr[m]):5.1f} gyro p50 {np.median(lg[m]):5.1f}")
        # ---------- posture tables
        hdr = (f"{'seg':6s} {'per':5s} {'n':>6s} | {'ref':>4s} {'rec p10/50/90':>14s} {'gyro':>5s} {'feet':>5s} {'ftilt':>5s} {'flat%':>5s} |"
               f" {'wp':>5s} {'wp>0.9':>6s} | {'wristz':>6s} {'w<10cm':>6s} {'elbz':>5s} {'headz':>5s} {'torz':>5s} {'pelz':>5s} {'kneez':>5s} | {'armknee':>7s} {'<12cm':>5s} |"
               f" err deg: {'hipP':>5s} {'knee':>5s} {'ankP':>5s} {'waiP':>5s} | q deg: {'hipP':>5s} {'knee':>5s} {'ankP':>5s}")
        P(hdr)
        Rr = d["Rrob"]
        zhead = d["z_torso"] + np.einsum("nj,j->n", Rr[:, 2], HEAD[rb])
        d["z_head"] = zhead.astype(np.float32)
        zw = np.minimum(d["z_wristL"], d["z_wristR"])
        ze = np.minimum(d["z_elbowL"], d["z_elbowR"])
        zk = np.minimum(d["z_kneeL"], d["z_kneeR"])
        wp = q[:, J["waist_pitch_joint"]]
        hipP = 0.5 * (q[:, J["left_hip_pitch_joint"]] + q[:, J["right_hip_pitch_joint"]])
        kn = 0.5 * (q[:, J["left_knee_joint"]] + q[:, J["right_knee_joint"]])
        ank = 0.5 * (q[:, J["left_ankle_pitch_joint"]] + q[:, J["right_ankle_pitch_joint"]])
        e_hip = 0.5 * (qe[:, J["left_hip_pitch_joint"]] + qe[:, J["right_hip_pitch_joint"]])
        e_kn = 0.5 * (qe[:, J["left_knee_joint"]] + qe[:, J["right_knee_joint"]])
        e_ank = 0.5 * (qe[:, J["left_ankle_pitch_joint"]] + qe[:, J["right_ankle_pitch_joint"]])
        e_wp = qe[:, J["waist_pitch_joint"]]
        D = np.degrees
        for sname, (a, b) in ALLSEG.items():
            for per, pm in (("early", early), ("late", late)):
                m = inclip & arrived & pm & (fr >= a) & (fr < b)
                if m.sum() < 10:
                    P(f"{sname:6s} {per:5s} {m.sum():6d}")
                    continue
                qref_hip = hipP[m] - e_hip[m]
                P(f"{sname:6s} {per:5s} {m.sum():6d} | {np.median(d['lean_ref'][m]):4.0f} {pct(lr[m],10):4.0f}/{pct(lr[m],50):3.0f}/{pct(lr[m],90):3.0f}"
                  f" {pct(lg[m],50):5.0f} {pct(lfe[m],50):5.0f} {pct(tilt[m],50):5.1f} {100*np.mean(tilt[m]<5):5.0f} |"
                  f" {D(np.median(wp[m])):5.1f} {100*np.mean(wp[m]>0.9*WP_LIM[rb]):6.0f} |"
                  f" {100*np.median(zw[m]):6.1f} {100*np.mean(zw[m]<0.10):6.0f} {100*np.median(ze[m]):5.1f} {100*np.median(zhead[m]):5.1f}"
                  f" {100*np.median(d['z_torso'][m]):5.1f} {100*np.median(d['z_pelvis'][m]):5.1f} {100*np.median(zk[m]):5.1f} |"
                  f" {100*np.median(d['d_arm_knee'][m]):7.1f} {100*np.mean(d['d_arm_knee'][m]<0.12):5.0f} |"
                  f"          {D(np.median(e_hip[m])):5.1f} {D(np.median(e_kn[m])):5.1f} {D(np.median(e_ank[m])):5.1f} {D(np.median(e_wp[m])):5.1f} |"
                  f"        {D(np.median(hipP[m])):5.0f} {D(np.median(kn[m])):5.0f} {D(np.median(ank[m])):5.0f}")
        # reference joint values (from qerr: q - qref)
        P("reference joints (median over arrived late rows) deg: " + " ".join(
            f"{s}: hipP {D(np.median((hipP-e_hip)[inclip & late & arrived & (fr>=a)&(fr<b)])):.0f} knee {D(np.median((kn-e_kn)[inclip & late & arrived & (fr>=a)&(fr<b)])):.0f} "
            f"ankP {D(np.median((ank-e_ank)[inclip & late & arrived & (fr>=a)&(fr<b)])):.0f} wp {D(np.median((wp-e_wp)[inclip & late & arrived & (fr>=a)&(fr<b)])):.1f};"
            for s, (a, b) in SEG.items()))
        # all rows (not only arrived) in the holds: lean
        for sname, (a, b) in SEG.items():
            m = inclip & late & (fr >= a) & (fr < b)
            P(f"[all rows, late] {sname}: n {m.sum()}, lean rec p50 {pct(lr[m],50):.0f}; arrived share {100*np.mean(arrived[m]):.0f}%")
        # ---------- survival into the holds
        ep, kstep = d["ep"], d["kstep"]
        nep = ep.max() + 1
        ep_start_frame = np.full(nep, 10**6)
        ep_start_frame[ep[kstep == 0]] = fr[kstep == 0]
        ep_last_frame = np.full(nep, -10**6)
        lastrow = np.r_[ep[1:] != ep[:-1], True]
        ep_last_frame[ep[lastrow]] = fr[lastrow]
        ep_bad = np.zeros(nep, bool)
        ep_bad[ep[lastrow]] = d["bad"][lastrow].astype(bool)
        ep_gs = np.zeros(nep)
        ep_gs[ep[kstep == 0]] = gs[kstep == 0]
        ep_late = ep_gs >= np.quantile(gs, 0.6)
        ep_early = ep_gs < np.quantile(gs, 0.3)
        for hname, (a, b), rend in (("hold1", (30, 60), 105), ("hold2", (255, 285), 325)):
            for per, em in (("early", ep_early), ("late", ep_late)):
                e = em & (ep_start_frame <= a - 30) & (ep_last_frame >= a)
                if e.sum() == 0:
                    continue
                lf = ep_last_frame[e]
                P(f"[survival] {hname} {per}: episodes alive at hold start (started <= {a-30}): {e.sum()}; alive at +10 {100*np.mean(lf>=a+10):.0f}%,"
                  f" +20 {100*np.mean(lf>=a+20):.0f}%, hold end {100*np.mean(lf>=b-1):.0f}%, rise end {100*np.mean(lf>=rend-1):.0f}%;"
                  f" median frames survived into the hold {np.median(np.minimum(lf, rend) - a):.0f}")
        # ---------- termination causes (terminal obs = next_critic_observations at frame+1)
        tr = d["term_rows"]
        tb = d["bad"][tr].astype(bool)
        f1 = fr[tr] + 1
        for sname, (a, b) in {**SEG, "desc1": (0, 30), "desc2": (210, 255), "carry": (105, 210)}.items():
            for per, pm in (("early", early), ("late", late)):
                m = tb & pm[tr] & (f1 >= a) & (f1 < b) & ~np.isnan(d["T_ori"])
                if m.sum() < 5:
                    continue
                cp, co, ca, cw = (d["T_pos"][m] > thr[0]), (d["T_ori"][m] > thr[1]), (d["T_ankle"][m] > thr[2]), (d["T_wrist"][m] > thr[2])
                none = ~(cp | co | ca | cw)
                P(f"[term] {sname:5s} {per:5s} n {m.sum():5d}: anchor-pos {100*cp.mean():3.0f}%  ori {100*co.mean():3.0f}%  ankle {100*ca.mean():3.0f}%  wrist {100*cw.mean():3.0f}%"
                  f"  (wrist only {100*np.mean(cw & ~cp & ~co & ~ca):3.0f}%, none-explained {100*none.mean():3.0f}%) | median pos {np.median(d['T_pos'][m]):.2f}"
                  f" ori {np.median(d['T_ori'][m]):.2f} ankle {np.median(d['T_ankle'][m]):.2f} wrist {np.median(d['T_wrist'][m]):.2f};"
                  f" lean robot/ref at termination {np.median(d['T_lean_rob'][m]):.0f}/{np.median(d['T_lean_ref'][m]):.0f}")
        # ---------- shallow posture search
        for sname, (a, b) in SEG.items():
            for per, pm in (("early", early), ("late", late)):
                m = inclip & arrived & pm & (fr >= a) & (fr < b)
                sh = m & (lr >= 30) & (lr <= 55) & (zw > 0.15)
                P(f"[shallow] {sname} {per}: rows lean 30-55 & wrists > 15 cm: {100*sh.sum()/max(m.sum(),1):.1f}%;"
                  f" lean<55: {100*np.mean(lr[m]<55):.1f}%, lean>100: {100*np.mean(lr[m]>100):.1f}%")
        # ---------- evolution over the collection (deciles of gs), holds, arrived
        dec = np.minimum((10 * (gs - gs.min()) / (gs.max() - gs.min() + 1)).astype(int), 9)
        line = "[evolution] lean rec p50 hold1/hold2 by decile of the collection: "
        for q_ in range(10):
            m1 = inclip & arrived & (dec == q_) & (fr >= 30) & (fr < 60)
            m2 = inclip & arrived & (dec == q_) & (fr >= 255) & (fr < 285)
            line += f" {q_}:{pct(lr[m1],50):.0f}/{pct(lr[m2],50):.0f}(n{m1.sum()//100})"
        P(line)
        line = "[evolution] full runs (start<=-1, reach motion end) per decile: "
        for q_ in range(10):
            e = (np.minimum((10 * (ep_gs - gs.min()) / (gs.max() - gs.min() + 1)).astype(int), 9) == q_) & (ep_start_frame <= -1)
            full = e & (ep_last_frame >= 400) & ~ep_bad
            line += f" {q_}:{full.sum()}/{e.sum()}"
        P(line)
        # ---------- samples for stage C
        S = {}
        for sname, (a, b) in SEG.items():
            for per, pm, nmax in (("late", late, 300), ("early", early, 120)):
                c = np.flatnonzero(inclip & arrived & pm & (fr >= a) & (fr < b))
                if len(c) == 0:
                    continue
                pick = np.sort(rng.choice(c, min(nmax, len(c)), replace=False))
                S[f"{sname}_{per}"] = pick
        rows = np.unique(np.concatenate(list(S.values())))
        samples[tag] = dict(rows=rows, frame=fr[rows], q29=d["q29"][rows], Rrob=d["Rrob"][rows], pp=d["pp"][rows],
                            lean_rec=lr[rows], lean_gyro=lg[rows], gs=gs[rows], eid=d["eid"][rows], z_head=zhead[rows],
                            zw=zw[rows], wp=wp[rows], **{"sel_" + k: np.searchsorted(rows, v) for k, v in S.items()},
                            robot=rb, dof_names=d["dof_names"])
        np.savez(f"{out}/samples_{tag}.npz", **samples[tag])
        del d


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
