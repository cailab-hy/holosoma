#!/usr/bin/env python3
"""Per-touchdown event table for the X2 loco foot-impact rollouts (CPU only, numpy).

Input: an npz written by validation/results/x2_loco/foot_impact/measure_foot_impact.py (200 Hz foot forces
`fxyz[T, 4, E, 2, 3]`, 50 Hz `foot_pos` (ankle_roll_link), `cp_pos`/`cp_vel` (foot_contact_point, the sole point
73.2 mm below the ankle-roll frame), `root`, `phase`, `dones`, `masses`).

The touchdown split is the one of ../foot_impact/analyze_foot_impact.py (imported, not copied): a foot is in contact
when Fz > 20 N, a touchdown is a rise above 20 N after >= 80 ms below it; the first 2 s and fallen envs are dropped.
Additionally an event needs 14 control steps before and 150 ms after it inside the rollout (a handful of events at the
very start/end are lost).

Timing convention. Control step t runs physics steps 4t..4t+3; the states logged at t are those at the end of physics
step 4t+3. A touchdown at physics step i = 4(tc+1)+k has its last pre-contact state sample at control step tc, and
the contact happens inside physics step i, i.e. (k, k+1] x 5 ms after that sample. `dt_c = (k+0.5) * 5 ms` is used as
the contact time after sample tc.

Foot tilt. foot_contact_point is rigidly 73.2 mm along -z of ankle_roll_link (URDF fixed joint, |foot-cp| =
73.20 +- 0.004 mm in the data), so n = (foot_pos - cp_pos)/|.| is the sole normal in world (2 of 3 orientation DOF).
The heading of the foot is not logged; it is approximated by the pelvis yaw (error = hip-yaw angle, it only mixes
pitch into roll and leaves the tilt magnitude exact). With n' = Rz(-yaw_pelvis) n, the height of a sole point (x, y)
(on the sole plane z = -73.2 mm of the ankle frame) relative to the contact point is dz = -n'_x x - n'_y y
(exact for a swing rotation). Sole points: the 14 end points of the 7 sole cylinders (r 15 mm, bottom at the cp
level, x from -56 mm (heel) to +132 mm (toe), y within +-45 mm), plus the cp itself.

usage (as a module):
    from touchdown_events import load, extract_events
    d = load(path); ev = extract_events(d, ground="plane")   # or ground="stance" for rough terrain
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FOOT_IMPACT = HERE.parent / "foot_impact"
sys.path.insert(0, str(FOOT_IMPACT))
from analyze_foot_impact import G, MIN_AIR, SKIP, THR, touchdowns  # noqa: E402  (reference event split)

PRE = 14  # control steps kept before the last pre-contact sample
POST = 6  # control steps kept after it
FW0, FW1 = 4, 31  # force window: physics steps i-4 .. i+30  (-20 ms .. +150 ms)

# sole geometry in the ankle_roll_link frame (URDF x2_ultra_29dof.urdf): 7 cylinders along x, radius 15 mm,
# axis z -58.2 mm (bottom at -73.2 mm = contact point level)
_CYL = [(0.0375, -0.045, 0.135), (0.038, -0.03, 0.174), (0.038, -0.015, 0.184), (0.038, 0.0, 0.188),
        (0.038, 0.015, 0.184), (0.038, 0.03, 0.174), (0.0375, 0.045, 0.135)]
SOLE_PTS = np.array([(x0 + s * L / 2, y) for x0, y, L in _CYL for s in (-1, 1)] + [(0.0, 0.0)])  # (15, 2)
HEEL_X, TOE_X = -0.056, 0.132
SOLE_W = 0.09  # outer cylinder axes, +-45 mm

# reward constants (config_values/loco/x2/reward.py, x2_ultra_29dof_loco_fast_sac)
SWING_H, FP_SIGMA, FP_W = 0.09, 0.008, 5.0
BAND, DEADZONE, LAND_W = 0.05, 0.2, -5.0
F_THR, F_CAP, FORCE_W = 617.6, 1500.0, -0.005
CTRL_DT = 0.02


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def yaw_xyzw(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def bezier(s):
    return 3 * s**2 - 2 * s**3


def ref_height(phi, swing_height=SWING_H):
    """feet_phase reference (_expected_foot_height): one Bezier bump over the whole gait cycle."""
    x = (phi + np.pi) / (2 * np.pi)
    up = swing_height * bezier(np.clip(2 * x, 0, 1))
    down = swing_height * (1 - bezier(np.clip(2 * x - 1, 0, 1)))
    return np.where(x <= 0.5, up, down)


def landing_cost(h, vz):
    """raw penalty_feet_landing_vel per foot and step: clip(1-h/0.05,0,1) * max(-vz-0.2,0)^2."""
    return np.clip(1 - h / BAND, 0, 1) * np.clip(-vz - DEADZONE, 0, None) ** 2


def tilt_fields(d):
    """sole normal in the pelvis-yaw frame -> (n'_x, n'_y) [T,E,2], dz of every sole point [T,E,2,P]."""
    n = d["foot_pos"] - d["cp_pos"]
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    yaw = yaw_xyzw(d["root"][..., 3:7])[..., None]
    nx = np.cos(yaw) * n[..., 0] + np.sin(yaw) * n[..., 1]
    ny = -np.sin(yaw) * n[..., 0] + np.cos(yaw) * n[..., 1]
    dz = -nx[..., None] * SOLE_PTS[:, 0] - ny[..., None] * SOLE_PTS[:, 1]
    return nx, ny, dz


def extract_events(d, ground="plane"):
    """One row per touchdown. ground='plane': heights are world z (plane at z=0, as the reward's ray cast);
    ground='stance': heights relative to the lowest sole point during this foot's following stance (rough terrain)."""
    fx = d["fxyz"]
    T, dec, E = fx.shape[:3]
    dt = float(d["physics_dt"])
    names = [str(x) for x in d["cmd_names"]]
    per = int(d["envs_per_cmd"])
    mass = d["masses"].astype(np.float64)
    bw = mass * G
    fz = fx[..., 2].transpose(2, 3, 0, 1).reshape(E, 2, T * dec).astype(np.float64)
    fh = np.linalg.norm(fx[..., :2], axis=-1).transpose(2, 3, 0, 1).reshape(E, 2, T * dec)
    fmax_ctrl = np.linalg.norm(fx, axis=-1).max(1)  # T, E, 2: max |F| over the substeps (contact-force penalty)
    fell = d["dones"].any(0)
    cpz = d["cp_pos"][..., 2].astype(np.float64)
    cpvz = d["cp_vel"][..., 2].astype(np.float64)
    pel_z = d["root"][..., 2]
    pel_vz = d["root"][..., 9]
    phase = d["phase"]
    nx, ny, dz = tilt_fields(d)
    zlow = cpz + dz.min(-1)
    skip = int(round(SKIP / dt))
    rows = {k: [] for k in ("cmd", "env", "foot", "i", "k", "tc", "mass")}
    arr = {k: [] for k in ("F", "Ftot", "Fh", "h_cp", "vz_cp", "h_low", "h_oth", "dht", "dml_lat", "pel_vz", "pel_z",
                           "phi", "phi_oth", "fmax")}
    sc = {k: [] for k in ("ground", "ground_oth", "dground")}
    for c in range(len(names)):
        for e in range(c * per, (c + 1) * per):
            if fell[e]:
                continue
            for f in range(2):
                o = 1 - f
                ev, _ = touchdowns(fz[e, f], dt)
                for i in ev:
                    tc = i // dec - 1
                    if i < skip or i + FW1 > T * dec or tc - PRE < 0 or tc + POST >= T:
                        continue
                    sl = slice(tc - PRE, tc + POST + 1)
                    st = slice(tc + 2, tc + POST + 1)  # 25..125 ms after contact: loaded stance
                    if ground == "plane":
                        g = 0.0
                        g_o = 0.0
                    else:
                        g = float(np.median(zlow[st, e, f]))
                        g_o = float(zlow[tc, e, o])  # other foot is in stance at this moment
                    rows["cmd"].append(c); rows["env"].append(e); rows["foot"].append(f); rows["i"].append(i)
                    rows["k"].append(i % dec); rows["tc"].append(tc); rows["mass"].append(mass[e])
                    arr["F"].append(fz[e, f, i - FW0:i + FW1] / bw[e])
                    arr["Ftot"].append(fz[e, :, i - FW0:i + FW1].sum(0) / bw[e])
                    arr["Fh"].append(fh[e, f, i - FW0:i + FW1] / bw[e])
                    arr["h_cp"].append(cpz[sl, e, f] - g)
                    arr["vz_cp"].append(cpvz[sl, e, f])
                    arr["h_low"].append(zlow[sl, e, f] - g)
                    arr["h_oth"].append(cpz[sl, e, o] - g_o)
                    arr["dht"].append(SOLE_PTS_DHT * nx[sl, e, f])
                    sgn = 1.0 if f == 0 else -1.0  # +y is the lateral side of the left foot
                    arr["dml_lat"].append(sgn * SOLE_W * ny[sl, e, f])
                    arr["pel_vz"].append(pel_vz[sl, e])
                    arr["pel_z"].append(pel_z[sl, e])
                    arr["phi"].append(phase[sl, e, f])
                    arr["phi_oth"].append(phase[sl, e, o])
                    arr["fmax"].append(fmax_ctrl[sl, e, f])
                    sc["ground"].append(g)
                    sc["ground_oth"].append(g_o)
                    sc["dground"].append(g - g_o)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out.update({k: np.asarray(v, dtype=np.float64) for k, v in arr.items()})
    out.update({k: np.asarray(v, dtype=np.float64) for k, v in sc.items()})
    out["bw"] = out["mass"] * G
    out["names"] = names
    out["dt"] = dt
    out["dt_c"] = (out["k"] + 0.5) * dt  # contact time after the last pre-contact sample (s)
    return out


# z_heel - z_toe per unit n'_x (dht > 0: toe lower = toe-first)
SOLE_PTS_DHT = TOE_X - HEEL_X

__all__ = ["load", "extract_events", "tilt_fields", "ref_height", "landing_cost", "PRE", "POST", "FW0", "FW1", "G",
           "THR", "MIN_AIR", "SKIP", "touchdowns", "SOLE_PTS", "FP_SIGMA", "FP_W", "LAND_W", "F_THR", "F_CAP",
           "FORCE_W", "CTRL_DT", "BAND", "DEADZONE"]
