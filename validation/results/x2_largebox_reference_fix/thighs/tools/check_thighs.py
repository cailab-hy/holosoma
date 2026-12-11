#!/usr/bin/env python3
"""Checks of the hands-on-thighs largebox clip against its source (feetcom/orig_fixed).

1. check_largebox_reference.py (H1-H11) with --cap 20 --release 10 --keep 113 197. Two of its checks fail by design:
   H4 (static waist load with NO hand support <= 20 Nm: the hands carry the rest) and H10 (forearm/hand >= 3 mm from the
   legs: the hand end-cap sits 2 mm from its thigh). They are replaced by:
   H4s  static support: per frame, hands within 5 mm of their thigh are contacts (friction pyramid, mu 0.5); the contact
        forces minimising the max |tau_j| / envelope_j over waist yaw/pitch/roll, shoulders, elbows, wrists (training
        MJCF masses; envelope = min(effort from robot.py, FastSAC PD reach kp (target bound - q)), so waist pitch at
        0.2826 rad gets 23.9 Nm and wrist pitch / roll 2.2 Nm) give max ratio <= 0.85 and waist pitch <= 20 Nm in every
        frame (the min-force LP must be feasible: every ratio <= 0.85 with waist pitch <= 20 Nm).
   H10s self-collision: the hand vs its own thigh 0-5 mm in contact frames and >= 0 everywhere (no penetration); every
        other arm pair (shoulder-yaw / elbow / wrist / hand vs legs, pelvis, torso, head, other arm) >= 3 mm; leg-leg >=
        3 mm; torso-leg >= 0 mm (edited frames).
2. Dynamics (reported): SG21 inverse dynamics (contacts, limits, friction loss off; armature + damping on) with the
   same LP (PD envelope incl. -kd qd); ZMP of a perfect tracker vs the 1-cm sole hull (contacts are internal forces).
usage (retargeting python, repo root): python -B check_thighs.py SRC.npz CAND.npz [--json out.json]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tlib  # noqa: E402
import build_largebox_reference as BL  # noqa: E402

E = tlib.E
GROUPS = {"waist_pitch": ["waist_pitch_joint"], "waist_roll": ["waist_roll_joint"], "waist_yaw": ["waist_yaw_joint"],
          "shoulder": [f"{s}_shoulder_{j}_joint" for s in tlib.SIDES for j in ("pitch", "roll", "yaw")],
          "elbow": [f"{s}_elbow_joint" for s in tlib.SIDES], "wrist_yaw": [f"{s}_wrist_yaw_joint" for s in tlib.SIDES],
          "wrist_pr": [f"{s}_wrist_{j}_joint" for s in tlib.SIDES for j in ("pitch", "roll")]}


def per_frame(C, q, contact_max=0.005):
    T = len(q)
    up = [C.names[i] for i in C.upper_idx]
    gi = {g: [up.index(n) for n in ns] for g, ns in GROUPS.items()}
    out = {k: np.zeros(T) for k in ("lean", "gapL", "gapR", "clear_other", "unsup_wp", "ratio", "wp_lp", "minF", "minF_ratio",
                                    "FnL", "FnR", "leg_leg", "torso_leg", "com", "elbL", "elbR")}
    out["grp"] = {g: np.zeros(T) for g in GROUPS}
    out["grp_minF"] = {g: np.zeros(T) for g in GROUPS}
    pairs = {s: tlib.clearance_pairs(C, s)[0] for s in tlib.SIDES}
    m = C.m
    legs_lr = [(g1, g2) for g1 in C.leg_geoms["left"] for g2 in C.leg_geoms["right"]]
    torso = [g for g in C.col if C.bname(g) == "torso_link"]
    torso_leg = [(g1, g2) for g1 in torso for g2 in C.leg_geoms["left"] + C.leg_geoms["right"]]
    contacts_all = []
    for t in range(T):
        d = C.kin(q[t])
        out["lean"][t] = C.lean(q[t])
        cons = []
        for s, k in zip(tlib.SIDES, ("gapL", "gapR")):
            ph, n, dist = tlib.contact_from_geom(C, q[t], s)
            out[k][t] = dist
            if dist <= contact_max:
                cons.append((C.hand_body[s], ph, n))
        d = C.kin(q[t])
        out["clear_other"][t] = min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for s in tlib.SIDES for a, b in pairs[s])
        out["leg_leg"][t] = min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in legs_lr)
        out["torso_leg"][t] = min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a, b in torso_leg)
        out["com"][t] = BL.measure(q[t])["com_margin"]
        out["elbL"][t] = np.degrees(q[t, C.qi["left_elbow_joint"]])
        out["elbR"][t] = np.degrees(q[t, C.qi["right_elbow_joint"]])
        g = C.gravity(q[t])
        out["unsup_wp"][t] = -g[C.dof["waist_pitch_joint"]]
        r, rr, tu, F = C.support_lp(q[t], cons)
        out["ratio"][t] = r
        out["wp_lp"][t] = -tu[up.index("waist_pitch_joint")]
        for gname, ids in gi.items():
            out["grp"][gname][t] = rr[ids].max()
        rm, rrm, tum, Fm = C.support_lp(q[t], cons, minforce=(0.85, 20.0))
        if Fm is None:
            out["minF"][t] = np.inf
            out["minF_ratio"][t] = np.inf
        else:
            fn = [f @ c[2] for f, c in zip(Fm, cons)]
            out["minF"][t] = sum(fn)
            out["minF_ratio"][t] = rrm.max()
            for gname, ids in gi.items():
                out["grp_minF"][gname][t] = rrm[ids].max()
            sides = [s for s in tlib.SIDES for c in cons if c[0] == C.hand_body[s]]
            for s, f in zip(sides, fn):
                out["FnL" if s == "left" else "FnR"][t] = f
        contacts_all.append(cons)
    out["contacts"] = contacts_all
    return out


def dynamics(C, q, contacts):
    """SG21 inverse dynamics + the contact LP with the velocity-dependent PD envelope; ZMP margins."""
    md = mujoco.MjModel.from_xml_path(tlib.TRAIN_MJCF)
    md.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
                            | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
    T = len(q)
    dt = C.dt
    inc = np.zeros((T - 1, md.nv))
    for t in range(T - 1):
        mujoco.mj_differentiatePos(md, inc[t], 1.0, q[t], q[t + 1])
    u = np.concatenate([np.zeros((1, md.nv)), np.cumsum(inc, 0)], 0)
    qv = savgol_filter(u, 21, 3, deriv=1, delta=dt, axis=0, mode="interp")
    qa = savgol_filter(u, 21, 3, deriv=2, delta=dt, axis=0, mode="interp")
    up = [C.names[i] for i in C.upper_idx]
    res = {k: np.zeros(T) for k in ("ratio", "wp_id", "wp_lp", "wp_env", "ratio_nohand")}
    res["worst"] = [""] * T
    dd = mujoco.MjData(md)
    g6, Rp, pp = np.zeros((T, 6)), np.zeros((T, 3, 3)), np.zeros((T, 3))
    for t in range(T):
        dd.qpos[:] = q[t]
        dd.qvel[:] = qv[t]
        dd.qacc[:] = qa[t]
        mujoco.mj_inverse(md, dd)
        tau = dd.qfrc_inverse.copy()
        g6[t], Rp[t], pp[t] = tau[:6], dd.xmat[1].reshape(3, 3), dd.xpos[1]
        jqd = qv[t, 6:]
        lohi = C.envelope(q[t], jqd)
        r, rr, tu, F = C.support_lp(q[t], contacts[t], tau=tau, lo_hi=lohi)
        r0, rr0, _, _ = C.support_lp(q[t], [], tau=tau, lo_hi=lohi)
        iw = up.index("waist_pitch_joint")
        res["ratio"][t], res["ratio_nohand"][t] = r, r0
        res["wp_id"][t] = -tau[C.dof["waist_pitch_joint"]]
        res["wp_lp"][t] = -tu[iw]
        res["wp_env"][t] = -lohi[0][C.names.index("waist_pitch_joint")]
        res["worst"][t] = up[int(np.argmax(rr))]
    zmp = np.array([BL.zmp_of(g6[t], Rp[t], pp[t]) for t in range(T)])
    _, res["zmp_margin"] = BL.zmp_margins(zmp, q)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("cand")
    ap.add_argument("--json", default=None)
    ap.add_argument("--every1", action="store_true")
    a = ap.parse_args(argv)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.main([a.src, a.cand, "--cap", "20", "--release", "10", "--keep", "113", "197", "--hand-clearance", "0.03",
                "--json", "/dev/null"])
    htxt = buf.getvalue()
    print("== check_largebox_reference.py (src = orig_fixed; H4 / H10 fail by design, replaced below)")
    print("\n".join(l for l in htxt.splitlines() if (l.startswith("  [") and len(l) > 4) or l.startswith("==")))
    js = htxt[htxt.index("{"):] if "{" in htxt else ""
    try:
        soft = json.loads(js)
        print("  soft: max joint change deg", soft["max_joint_change_deg"], "| root move cm", soft["root_pos_change_cm_max"],
              "| limits_dof_pos raw penalty per step [orig, cand]", soft["limit_penalty_per_step_raw [orig, cand]"],
              "| max joint acc [orig, cand]", soft["max_joint_acc_rad_s2 [orig, cand]"])
    except Exception:
        pass
    C = tlib.Ctx(a.src)
    q = np.load(a.cand)["joint_pos"].astype(float)
    T = len(q)
    edited = np.abs(q - C.q0).max(1) > 0
    pf = per_frame(C, q)
    cont = (pf["gapL"] <= 0.005) | (pf["gapR"] <= 0.005)
    both = (pf["gapL"] <= 0.005) & (pf["gapR"] <= 0.005)
    ok4 = (pf["ratio"] <= 0.85 + 1e-6).all() and np.isfinite(pf["minF"]).all()
    print(f"  [{'ok' if ok4 else 'FAIL'}] H4s static support: max minimax ratio {pf['ratio'].max():.2f} (frame {int(pf['ratio'].argmax())}),"
          f" frames with min-force LP infeasible (ratio<=0.85, wp<=20 Nm) {int((~np.isfinite(pf['minF'])).sum())};"
          f" unsupported static waist load max {pf['unsup_wp'].max():.1f} Nm; frames with a hand on its thigh {int(cont.sum())} (both {int(both.sum())})")
    gaps = np.minimum(pf["gapL"], pf["gapR"])
    gap_in = np.concatenate([pf["gapL"][pf["gapL"] <= 0.005], pf["gapR"][pf["gapR"] <= 0.005]])
    ok10 = (gaps.min() >= 0) and (pf["clear_other"][edited].min() >= 0.003) and (pf["leg_leg"][edited].min() >= 0.003) and (pf["torso_leg"][edited].min() >= 0)
    print(f"  [{'ok' if ok10 else 'FAIL'}] H10s self: hand-thigh gap min {gaps.min()*1000:.2f} mm (contact frames {gap_in.min()*1000:.2f}-{gap_in.max()*1000:.2f} mm);"
          f" other arm pairs min {pf['clear_other'][edited].min()*1000:.1f} mm; leg-leg {pf['leg_leg'][edited].min()*1000:.1f} mm; torso-leg {pf['torso_leg'][edited].min()*1000:.1f} mm")
    dyn = dynamics(C, q, pf["contacts"])
    dsrc = dynamics(C, C.q0, [[] for _ in range(T)])
    segs = {"stoop1 0-112": (0, 113), "carry 113-197": (113, 198), "stoop2 198-324": (198, 325)}
    print("\n== per segment (cand) | static: lean max, unsupported waist load max, minimax ratio max, min-force total Fn max (N), "
          "min-force worst ratio | dyn SG21: minimax max, frames > 0.85 / > 1.0, no-hand frames > 1.0 (src) | ZMP margin min cm")
    for name, (s0, s1) in segs.items():
        sl = slice(s0, s1)
        fin = pf["minF"][sl][np.isfinite(pf["minF"][sl])]
        print(f"  {name:15s} lean {pf['lean'][sl].max():5.1f} | unsup {pf['unsup_wp'][sl].max():5.1f} | ratio {pf['ratio'][sl].max():.2f} | "
              f"Fn {fin.max() if len(fin) else 0:5.1f} | mF-ratio {pf['minF_ratio'][sl].max():.2f} | dyn {dyn['ratio'][sl].max():.2f}, "
              f"{int((dyn['ratio'][sl] > 0.85).sum())} / {int((dyn['ratio'][sl] > 1.0).sum())}, nohand>1 {int((dyn['ratio_nohand'][sl] > 1.0).sum())} "
              f"({int((dsrc['ratio_nohand'][sl] > 1.0).sum())}) | ZMP {np.nanmin(dyn['zmp_margin'][sl])*100:5.1f} (src {np.nanmin(dsrc['zmp_margin'][sl])*100:5.1f})")
    print("\n== static ratio by joint group (minimax LP / min-force LP), max over contact frames")
    for gname in GROUPS:
        a1 = pf["grp"][gname][cont].max() if cont.any() else np.nan
        a2 = pf["grp_minF"][gname][cont].max() if cont.any() else np.nan
        print(f"  {gname:12s} {a1:.2f} / {a2:.2f}")
    csrc = np.array([BL.measure(qq)["com_margin"] for qq in C.q0])
    print(f"\n== static CoM margin (1-cm sole hull) min: stoop1 {np.nanmin(pf['com'][:113])*100:.1f} (src {np.nanmin(csrc[:113])*100:.1f}), "
          f"stoop2 {np.nanmin(pf['com'][198:])*100:.1f} (src {np.nanmin(csrc[198:])*100:.1f}) cm; elbow min {min(pf['elbL'].min(), pf['elbR'].min()):.0f} deg")
    print("\n== every 5th frame: lean | gap L/R mm | unsup wp Nm | minimax ratio, wp with hands Nm | min-force Fn L/R N | dyn ratio (worst) | ZMP cm | CoM cm (src)")
    step = 1 if a.every1 else 5
    for t in range(0, T, step):
        print(f"  f{t:3d} {pf['lean'][t]:5.1f} | {pf['gapL'][t]*1000:6.1f} {pf['gapR'][t]*1000:6.1f} | {pf['unsup_wp'][t]:5.1f} | "
              f"{pf['ratio'][t]:.2f} {pf['wp_lp'][t]:5.1f} | {pf['FnL'][t]:5.1f} {pf['FnR'][t]:5.1f} | {dyn['ratio'][t]:.2f} ({dyn['worst'][t][:-6]}) | "
              f"{dyn['zmp_margin'][t]*100:5.1f} ({dsrc['zmp_margin'][t]*100:5.1f}) | {pf['com'][t]*100:5.1f} ({csrc[t]*100:5.1f})")
    if a.json:
        ser = {k: (v.tolist() if isinstance(v, np.ndarray) else None) for k, v in pf.items() if isinstance(v, np.ndarray)}
        ser.update({f"dyn_{k}": v.tolist() for k, v in dyn.items() if isinstance(v, np.ndarray)})
        ser["dyn_worst"] = dyn["worst"]
        ser["H_text"] = htxt
        with open(a.json, "w") as f:
            json.dump(ser, f)


if __name__ == "__main__":
    main()
