"""Experiment B: full robot, free base on a floor, PD to a fixed reference stoop pose for 2 s.

Arms (shoulder-yaw / elbow / wrist-pitch / hand capsules) do not collide with the floor unless 'hands' is set.
The robot starts at the reference pose, lowered so the lowest foot capsule touches the floor, zero velocity.
All joint targets = reference clipped to the FastSAC bound; waist-pitch target per mode (see expA):
  ref / back / soft, or 'lock' (waist pitch held by an equality constraint = infinite motor, control).
Fall = pelvis drops > 0.15 m, or torso lean deviates > 25 deg from the reference, or a non-foot, non-arm geom
touches the floor.
"""

import itertools
import json
import sys

import mujoco
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from frame_scan import foot_points, hull_margin
from x2sim import (
    ARM_GEOMS,
    CAP24,
    FOOT_GEOMS,
    HERE,
    ORIG,
    WP,
    build,
    dof_constraint_split,
    fastsac_bounds,
    gains,
    load_clip,
    pd,
    torso_lean_deg,
)

SOFT = 0.9 * 0.314
HI = 0.314


def run(jp_f, E, bound_back, mode, hands=False, dt=0.005, T=2.0, kp_wp=40.0, kd_wp=5.0):
    lock = jp_f[7 + WP] if mode == "lock" else None
    m, d, qadr, vadr, jid = build(floor=True, dt=dt, arm_floor_contact=hands, lock_waist_pitch=lock)
    kp, kd, Emax = gains(kp_wp=kp_wp, kd_wp=kd_wp, E_waist=E)
    lo, hi = fastsac_bounds()
    lo = lo.copy()
    lo[WP] = bound_back
    target = np.clip(jp_f[7:], lo, hi)
    d.qpos[:7] = jp_f[:7]
    d.qpos[qadr] = jp_f[7:]
    mujoco.mj_forward(m, d)
    lean_ref = torso_lean_deg(m, d)
    zmin = min(d.geom_xpos[m.geom(g).id][2] - m.geom_size[m.geom(g).id][0] for g in FOOT_GEOMS)
    d.qpos[2] -= zmin
    # load at the soft limit (for the 'soft' target)
    d.qpos[qadr[WP]] = SOFT
    mujoco.mj_forward(m, d)
    need_soft = -float(d.qfrc_bias[vadr[WP]])
    d.qpos[qadr[WP]] = jp_f[7 + WP]
    mujoco.mj_forward(m, d)
    if mode == "back":
        target[WP] = bound_back
    elif mode in ("ref", "lock"):
        target[WP] = np.clip(jp_f[7 + WP], bound_back, HI)
    elif mode == "soft":
        target[WP] = np.clip(SOFT - need_soft / kp_wp, bound_back, HI)
    if mode == "lock":
        kp[WP] = 0.0
        kd[WP] = 0.0
    z0 = d.qpos[2]
    xy0 = d.qpos[:2].copy()
    bad_geoms = {
        m.geom(i).id
        for i in range(m.ngeom)
        if m.geom(i).name not in FOOT_GEOMS + ARM_GEOMS + ["floor"] and (m.geom_contype[i] or m.geom_conaffinity[i])
    }
    arm_ids = {m.geom(g).id for g in ARM_GEOMS}
    floor = m.geom("floor").id
    n = int(round(T / dt))
    fell_t = None
    fell_why = ""
    log = []
    for k in range(n):
        pd(d, qadr, vadr, target, kp, kd, Emax)
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        t = (k + 1) * dt
        lean = torso_lean_deg(m, d)
        hand_f = 0.0
        bad = False
        for c in d.contact[: d.ncon]:
            pair = {c.geom1, c.geom2}
            if floor in pair:
                other = (pair - {floor}).pop()
                if other in bad_geoms:
                    bad = True
                if other in arm_ids:
                    f6 = np.zeros(6)
                    pass
        # hand normal force (sum over arm-floor contacts)
        for i in range(d.ncon):
            c = d.contact[i]
            if floor in (c.geom1, c.geom2) and ((c.geom1 in arm_ids) or (c.geom2 in arm_ids)):
                f6 = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, f6)
                hand_f += f6[0]
        lim, fri, oth = dof_constraint_split(m, d, vadr[WP], jid[WP])
        q = d.qpos[qadr[WP]]
        qd = d.qvel[vadr[WP]]
        motor = -float(np.clip(kp[WP] * (target[WP] - q) - kd[WP] * qd, -E, E))
        com = d.subtree_com[m.body("pelvis").id]
        cp, ap = foot_points(m, d)
        marg = hull_margin(cp, com[:2]) if len(cp) >= 3 else float("nan")
        log.append((t, d.qpos[2] - z0, lean, q, motor, -lim, hand_f, marg, np.linalg.norm(d.qpos[:2] - xy0)))
        if fell_t is None:
            why = []
            if d.qpos[2] - z0 < -0.15:
                why.append("pelvis drop")
            if abs(lean - lean_ref) > 25:
                why.append(f"lean {lean:.0f}")
            if bad:
                why.append("body-floor contact")
            if why:
                fell_t = t
                fell_why = ",".join(why)
    L = np.array(log)
    tail = L[-int(0.5 / dt) :] if fell_t is None else L[max(0, int(fell_t / dt) - int(0.25 / dt)) : int(fell_t / dt)]
    if len(tail) == 0:
        tail = L[:1]
    return dict(
        E=E,
        bound=bound_back,
        mode=mode,
        hands=hands,
        target=float(target[WP]),
        lean_ref=lean_ref,
        fell_t=fell_t,
        fell_why=fell_why,
        final_dz=float(L[-1, 1]),
        final_lean=float(L[-1, 2]),
        final_dxy=float(L[-1, 8]),
        q=float(tail[:, 3].mean()),
        motor=float(tail[:, 4].mean()),
        stop=float(tail[:, 5].mean()),
        hand_N=float(tail[:, 6].mean()),
        com_margin0=float(L[0, 7]),
        com_margin_end=float(L[-1, 7]),
        lean_0p5=float(L[int(0.5 / dt) - 1, 2]),
        lean_1p0=float(L[int(1.0 / dt) - 1, 2]),
    )


def fmt(r):
    st = f"FELL t={r['fell_t']:.2f}s ({r['fell_why']})" if r["fell_t"] is not None else "UP for 2 s"
    return (
        f"E{r['E']:>3.0f} bnd {r['bound']:+.3f} {r['mode']:>4s}{' +hands' if r['hands'] else '       '} tgt {r['target']:+.3f} | {st:42s} | "
        f"lean ref {r['lean_ref']:5.1f} @0.5s {r['lean_0p5']:5.1f} @1s {r['lean_1p0']:5.1f} end {r['final_lean']:6.1f} | dz {r['final_dz'] * 100:+6.1f} cm dxy {r['final_dxy'] * 100:5.1f} cm | "
        f"waist q {r['q']:.3f} motor {r['motor']:5.1f} stop {r['stop']:5.1f} hand {r['hand_N']:5.1f} N | CoM margin t0 {r['com_margin0'] * 100:+5.1f} cm"
    )


if __name__ == "__main__":
    out = {}
    clips = {"orig": (ORIG, [45, 58, 252, 270]), "cap24": (CAP24, [13, 45, 252, 270])}
    for tag, (path, frames) in clips.items():
        jp, fps = load_clip(path)
        for f in frames:
            print(f"\n===== {tag} frame {f}")
            res = []
            cases = [(E, b, mo, False) for E, b, mo in itertools.product((24.0, 48.0), (-0.314, -0.9), ("ref", "back", "soft"))]
            cases = [c for c in cases if not (c[2] == "ref" and c[1] != -0.314)]
            cases += [(24.0, -0.314, "lock", False), (24.0, -0.314, "ref", True), (24.0, -0.314, "back", True), (48.0, -0.9, "soft", True)]
            for E, b, mo, hands in cases:
                r = run(jp[f], E, b, mo, hands=hands)
                res.append(r)
                print(fmt(r), flush=True)
            out[f"{tag}_f{f}"] = res
    json.dump(out, open(f"{HERE}/expB.json", "w"), indent=0)
    jp, _ = load_clip(ORIG)
    print("\n== dt check (orig f252)")
    for mo in ("ref", "lock"):
        print("dt 0.002: " + fmt(run(jp[252], 24.0, -0.314, mo, dt=0.002)))
