"""Experiment A: pelvis welded at a deep-stoop reference pose, isolated waist-pitch holding capacity.

All joints are PD-held (software PD, 200 Hz) at the reference; contacts disabled (arms touch nothing).
Waist-pitch target modes:
  back : the most backward target the bound allows (capacity test)
  ref  : the reference value clipped to the bound (a tracker that just targets the reference)
  soft : the target that would hold the waist at the 0.9 soft limit (0.2826) with the motor alone,
         q_s + tau_needed/kp, clipped to the bound
Waist pitch starts at the soft limit 0.2826 (just off the +0.314 stop), zero velocity; 3 s; metrics averaged
over the last 0.5 s.  Signs: 'back' torques positive = pushing the trunk up (toward negative pitch).
"""

import itertools
import json
import sys

import mujoco
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from x2sim import CAP24, HERE, ORIG, WP, build, dof_constraint_split, fastsac_bounds, gains, load_clip, pd, torso_lean_deg

SOFT = 0.9 * 0.314
HI = 0.314


def run_case(jp_f, E, bound_back, kp_wp, kd_wp, mode, dt=0.005, T=3.0, q0=SOFT, solref=None):
    root = (jp_f[:3], jp_f[3:7])
    m, d, qadr, vadr, jid = build(fixed_root=root, floor=False, contacts=False, dt=dt)
    if solref is not None:
        m.jnt_solref[jid[WP]] = solref
    kp, kd, Emax = gains(kp_wp=kp_wp, kd_wp=kd_wp, E_waist=E)
    lo, hi = fastsac_bounds()
    lo = lo.copy()
    lo[WP] = bound_back
    target = np.clip(jp_f[7:], lo, hi)
    # reference lean and load at the reference pose / at the soft limit
    d.qpos[qadr] = jp_f[7:]
    mujoco.mj_forward(m, d)
    lean_ref = torso_lean_deg(m, d)
    d.qpos[qadr[WP]] = SOFT
    mujoco.mj_forward(m, d)
    need_soft = -float(d.qfrc_bias[vadr[WP]])  # backward torque needed to hold at the soft limit
    if mode == "back":
        target[WP] = bound_back
    elif mode == "ref":
        target[WP] = np.clip(jp_f[7 + WP], bound_back, HI)
    elif mode == "soft":
        target[WP] = np.clip(SOFT - need_soft / kp_wp, bound_back, HI)
    d.qpos[qadr] = jp_f[7:]
    d.qpos[qadr[WP]] = q0
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    n = int(round(T / dt))
    tail = int(round(0.5 / dt))
    rec = []
    for k in range(n):
        tau, raw = pd(d, qadr, vadr, target, kp, kd, Emax)
        mujoco.mj_step(m, d)
        if k >= n - tail:
            mujoco.mj_forward(m, d)  # efc_* for the post-step state; qfrc_applied unchanged
            lim, fri, oth = dof_constraint_split(m, d, vadr[WP], jid[WP])
            q = d.qpos[qadr[WP]]
            qd = d.qvel[vadr[WP]]
            # motor torque the PD would command in this state
            t_now = float(np.clip(kp_wp * (target[WP] - q) - kd_wp * qd, -E, E))
            rec.append(
                (
                    q,
                    qd,
                    -t_now,
                    -lim,
                    -fri,
                    -float(d.qfrc_passive[vadr[WP]]),
                    -float(d.qfrc_bias[vadr[WP]]),
                    torso_lean_deg(m, d),
                    float(abs(np.clip(kp_wp * (target[WP] - q) - kd_wp * qd, -1e9, 1e9)) > E + 1e-9),
                )
            )
    r = np.array(rec)
    mq = r.mean(0)
    return dict(
        E=E,
        bound=bound_back,
        kp=kp_wp,
        kd=kd_wp,
        mode=mode,
        target=float(target[WP]),
        q=float(mq[0]),
        qd_absmax=float(np.abs(r[:, 1]).max()),
        motor_back=float(mq[2]),
        stop_back=float(mq[3]),
        fric_back=float(mq[4]),
        damp_back=float(mq[5]),
        load=float(mq[6]),
        lean=float(mq[7]),
        lean_ref=lean_ref,
        saturated=float(mq[8]),
        on_stop=bool(mq[3] > 0.05),
        need_soft=need_soft,
    )


def fmt(r):
    return (
        f"E{r['E']:>3.0f} bnd {r['bound']:+.3f} kp{r['kp']:>4.0f} {r['mode']:>4s} tgt {r['target']:+.3f} | "
        f"q {r['q']:.4f} {'STOP' if r['on_stop'] else '    '} | motor {r['motor_back']:5.1f}{'*' if r['saturated'] > 0.5 else ' '} "
        f"stop {r['stop_back']:5.1f} fric {r['fric_back']:+5.2f} visc {r['damp_back']:+.2f} = load {r['load']:5.1f} | "
        f"lean {r['lean']:5.1f} (ref {r['lean_ref']:5.1f}) | stop share {100 * r['stop_back'] / r['load']:4.0f}%"
    )


if __name__ == "__main__":
    out = {}
    clips = {"orig": (ORIG, [45, 58, 252, 270]), "cap24": (CAP24, [13, 45, 252, 270])}
    for tag, (path, frames) in clips.items():
        jp, fps = load_clip(path)
        for f in frames:
            print(f"\n===== {tag} frame {f}  (ref waist_pitch {jp[f, 7 + WP]:.4f})")
            res = []
            for kp_wp, E, bound, mode in itertools.product(
                (40.0, 100.0, 200.0), (24.0, 48.0), (-0.314, -0.6, -0.9), ("back", "ref", "soft")
            ):
                if mode == "ref" and bound != -0.314:
                    continue  # ref target does not depend on the backward bound
                r = run_case(jp[f], E, bound, kp_wp, 5.0, mode)
                res.append(r)
                print(fmt(r))
            out[f"{tag}_f{f}"] = res
    json.dump(out, open(f"{HERE}/expA.json", "w"), indent=0)
    # convergence / stiffness checks on one configuration
    jp, _ = load_clip(ORIG)
    print("\n== checks (orig f252, kp40, E24 / E48, back, bound -0.314)")
    for E in (24.0, 48.0):
        for dt, solref in ((0.005, None), (0.001, None), (0.005, (0.005, 1.0))):
            r = run_case(jp[252], E, -0.314, 40.0, 5.0, "back", dt=dt, solref=solref)
            print(f"dt {dt} solref {solref}: " + fmt(r))
        r = run_case(jp[252], E, -0.314, 40.0, 5.0, "back", q0=0.0)
        print("start q0=0.0     : " + fmt(r))
