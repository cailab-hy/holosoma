#!/usr/bin/env python3
"""Common post-processing of an X2 whole-body-tracking reference: every clip gets its feet from the same rules.

The retargeted clips ask for things the hardware cannot do with a rigid 19-cm sole and +-15 deg of ankle roll: the
soles rock and dig 20-25 mm into the floor while standing, and a swing foot comes down on a toe or an edge. This tool
edits the legs (the root: jitter, and height where a leg cannot reach; the arms only for clearance), with the
generalised machinery of validation/results/x2_largebox_reference_fix/feetcom/fix_feet_com.py (imported, not edited:
leg IK, ramps, floor lift, jitter caps, leg clearance, arm clearance, acceleration clean-up, and the largebox CoM /
ZMP stages).

THE RULES (the same code and the same defaults for every clip)
  1 Floor    No sole point below z = 0 in any frame; in stance the lowest sole point is exactly at z = 0.
  2 Stance   A stance phase is a run of >= --min-run frames with the sole on the floor (lowest sole point < --contact),
             the sole centre slow (Savitzky-Golay 9-frame 3-D speed < --v-slow, 0.25 m/s as measure_reference_feet.py)
             and the heading slow (yaw rate < --yaw-slow, 60 deg/s: a pivot is not a stance); short contact gaps are
             merged, the heel-off before a step and the heel strike after one are cut off. In a stance phase the sole
             is flat and pinned: sole-centre xy and heading = their medians over the phase. What the source does on
             the floor outside the stance phases (slides, pivots, toe bounces) is kept; where it would be below the
             floor the foot is lifted by the smallest smooth amount. The tool reports how much slide / pivot is left.
  3 Landing  A touchdown is the end of a flight (lowest sole point >= --touch) that rose >= --swing-min.
             Contact: the source's first touch, or up to --land-delay frames later: (a) the first frame at which the
             leg reaches a flat foot at the landing pin with the knee >= --land-knee (the source touches with its toe
             while the pelvis is still too high for a flat foot), and (b) one frame more for as long as the leg's
             reach does not allow the descent cap below, or allows it only with a corner in the descent (more than
             half of --land-acc over that bound). From contact the foot is pinned (a landing phase: up to the first
             frame where the source's sole centre is slow, or joined to the stance phase that follows), so nothing
             slides after contact.
             Approach: over the last --land-flat frames before contact the sole is flat and the lowest sole point
             comes down at <= --land-vz (and is >= --land-height at the start of that window, so the last 5 cm are
             inside it); over the last --land-still frames the sole centre is over the pin (no horizontal motion).
             The foot turns flat and moves over the pin with C2 weights over the --land-ramp frames before (not
             before the lift-off, nor before the apex of a kick, whose height is kept). The height never goes under
             what the leg can reach with the pelvis where it is (knee >= the landing knee, hips --reach-margin inside
             their limits), and from --land-lead frames before the flat window to the frame after contact its
             acceleration is bounded (--land-acc): the foot slows down before the capped window and before contact
             instead of meeting the reach bound, the cap or the floor in a corner (a corner in the foot path is a
             one-frame knee reversal near a straight leg).
             Ankles: in the stance and landing phases (and the flat approach) the ankle pitch / roll stay
             --ankle-margin inside their limits.
             Placement: where a phase is out of reach with the clip's pelvis (ankle range; the flat foot at its
             approach height; a landing knee straighter than --land-knee; the other leg closer than the leg
             clearance), its placement (sole-centre xy and heading) is changed by the smallest amount that makes every
             frame of the phase reachable (grid in order of size, then local refinement; a phase that the foot enters
             on the floor within two ramps of the previous one starts from that one's change). The change comes in
             with the approach weights, is carried while the foot stays on the floor and decays after a lift-off.
             Ramps: outside a phase the pose is blended between the pin and the source with a C2 weight over
             --ramp frames, so the foot reaches and leaves its pin with zero velocity.
  4 Jitter   The root's single-frame acceleration is capped at --root-acc per axis and the pelvis's single-frame
             angular acceleration at --pelvis-acc, by the smallest change (as fix_feet_com). For the root the cap is
             applied to the acceleration on top of the root's own smooth motion (--root-acc-trend, Savitzky-Golay 11
             frames): a kick or a bounce has real root accelerations of 10-15 m/s2 that a plain 4 m/s2 cap would
             flatten (kick2: by 37 mm). 75-90 % of the clips' root acceleration is above 6 Hz (retarget noise), and a
             pinned foot passes it on to the knee, so the cap on top of the trend is 1 m/s2 (root moved <= 5.4 mm).
  Reach      Where a leg still cannot hold its target with the knee >= --knee-ok, the root drops by the smallest
             smooth amount; where a joint limit keeps a pinned sole from being flat, the leg solve keeps position,
             heading and the floor and gets as flat as the limits allow (reported).
  Clearance  A swing foot closer to the other leg than --leg-clearance (or than the clip's own closest approach, up to
             --leg-keep) is pushed sideways (smooth profile). An arm closer than --self-clearance to the legs, pelvis,
             torso or the other arm, or less than --hand-clearance above the floor, is moved by the smallest change
             of shoulder pitch / roll and elbow (--arms 0: off).
  Branches   Every frame's legs are solved on their own. A leg outside its pinned phases that is limit-bound (several
             solutions), or on its target by another way than its neighbours, is re-solved next to the mean of its two
             neighbouring frames (forward / backward sweeps), so no frame sits on another branch than its neighbours.
             An approach in the air is solved from the clip's own leg (a chambered kick sits on its knee / ankle stops).
  Clean-up   Joint accelerations that the edit pushed over the clip's own per-joint maximum are smoothed in small
             windows (inside the joint limits) where the joint is free; each window is kept unless it breaks a check
             itself (the log names the check); what is left is reported (not a rule).
  Self-check besides the rules: no new one-frame glitch or reversal in any joint (the definitions of
             check_reference_smoothness.py), joint limits, joint speeds no higher than the URDF limits or the clip's.

PER-CLIP OPTIONS (off by default; they are what a paper would list as per-clip adjustments)
  --com-shift     backward root shift for the static CoM and the dynamic ZMP in the stoops (largebox); needs
                  --keep-carry, --shift-zone, --zmp-stoops; --trunk-min / --trunk-keep turn the torso-thigh lift on
  --place-move, --place-turn    how far a placement may be changed (200 mm, 60 deg)
  --place-reach   how much a placement is moved for a slower descent where the pelvis is too high for the rule
  --landing 0     rule 3 off: the stance-only pipeline of fix_feet_com (pins adjusted on its small yaw / lateral grid)
  --yaw-slow 0    no heading criterion in the stance detector

usage (retargeting python, from the repo root; deterministic; kick2 ~5 min, dance1 ~6 min with 16 free cores):
  python -B apply_reference_rules.py IN.npz OUT.npz [--report REPORT.json] [--schedule-out SCHED.npz] [--approach-log]
  python -B apply_reference_rules.py IN.npz OUT.npz --phases-only          (stance phases and touchdowns, no edit)
  run_rules.sh NAME IN.npz [options]      (build + measure_reference_feet.py before / after + check_reference_rules.py
                                           + check_reference_smoothness.py)
Regression against fix_feet_com (largebox, the feet stage of feetcom/build_logs/cap22_input_noshift.log; the values
that differ from the common defaults are the old tool's):
  python -B apply_reference_rules.py validation/results/x2_reference_rules/originals/sub3_largebox_003_mj.npz OUT.npz \
      --landing 0 --yaw-slow 0 --v-slow 0.15 --root-acc 4 --root-acc-trend 0 \
      --keep-carry 113 197 --shift-zone 112 198 --zmp-stoops 104 210
  (regression/run_regression.sh: bit-identical to feetcom/cap22_fixed/input_feet_fixed_noshift.npz)
Exit code 0 when every self-check passes (printed at the end), 2 otherwise.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True  # nothing is written next to the imported fix_feet_com.py

import cvxpy as cp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

HERE = Path(__file__).resolve()
FFC_REL = "validation/results/x2_largebox_reference_fix/feetcom/fix_feet_com.py"


def _load_ffc():
    """fix_feet_com.py as a library (its main() is not used). Registered in sys.modules: the worker pools pickle its
    functions by module name."""
    path = HERE.parents[3] / FFC_REL
    spec = importlib.util.spec_from_file_location("x2_fix_feet_com", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ffc = _load_ffc()
G = ffc.G  # per-process state of the library, filled before each worker pool forks
SIDES, LEG = ffc.SIDES, ffc.LEG
SUPPORT_Z = ffc.SUPPORT_Z
runs, smootherstep, rz = ffc.runs, ffc.smootherstep, ffc.rz
kin, foot_state, tilt_deg, tilt_total = ffc.kin, ffc.foot_state, ffc.tilt_deg, ffc.tilt_total
FREE, RAMP, APPROACH, ATTRACT = 0, 1, 2, 3  # how a frame's foot target is made (see rebuild_targets)
_ffc_solve_legs_orig = ffc.solve_legs


# ----------------------------------------------------------------------------------------------------------------------
# rule 3: per-frame leg joint ranges (ankle margin in stance / landing) for every leg solve of the library
def leg_ik_air(q, s, tpos, tR, x0, reg=None):
    """Bounded least squares on the ankle's 6-D pose error (m; rad x 0.1 m) from x0, for a foot in the air whose exact
    pose is outside the joint limits (a chambered kick sits on its knee and ankle stops, so any change of its target
    is out of reach). Unlike the floor solve of the library (position and heading hard, pitch / roll free) the error
    is spread evenly and the joints are tied weakly to x0 (air_reg m per rad), so the leg stays on x0's branch and
    moves continuously with the target."""
    m, d = G["m"], G["d"]
    cols, body = G["leg_cols"][s], G["ankle"][s]
    lo, hi = G["leg_rng"][s][:, 0], G["leg_rng"][s][:, 1]

    xs = np.clip(x0, lo + 1e-9, hi - 1e-9)
    reg = G["opts"]["air_reg"] if reg is None else reg

    def res(x):
        q[cols] = x
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        return np.r_[d.xpos[body] - tpos, 0.1 * Rot.from_matrix(d.xmat[body].reshape(3, 3) @ tR.T).as_rotvec(), reg * (x - xs)]

    sol = least_squares(res, xs, bounds=(lo, hi), xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=300)
    q[cols] = sol.x
    r = res(sol.x)
    return max(np.linalg.norm(r[:3]), np.linalg.norm(r[3:6]))


def solve_legs_rules(q, t, targets):
    """ffc.solve_legs with the leg joint ranges of frame t (ankle pitch / roll narrowed by the margin times the
    frame's stance weight) and, for a foot target more than air_min above the floor, the air solve where the exact
    pose is out of reach. Installed as ffc.solve_legs, so ffc.pose / build_frame / min_drop / min_push use it."""
    out = {}
    for s in SIDES:
        G["leg_rng"][s] = G["rng_t"][s][t]
        tpos, tR, stance = targets[s]
        cols = G["leg_cols"][s]
        x0 = q[cols].copy()
        air = not stance and ((tpos + G["ends"][s] @ tR.T)[:, 2] - G["rad"][s]).min() > G["opts"]["air_min"]
        if air and G["kind_t"][s][t] == APPROACH:
            # an approach in the air: the air solve from the clip's own leg (the exact solve can land on another branch
            # in one frame and not in the next where the clip's leg sits on its stops, as in a chambered kick)
            r = leg_ik_air(q, s, tpos, tR, G["q0_ref"][t, cols].copy())  # the branch next to the clip's leg
            if G["wR_t"][s][t] >= 1.0:  # flat frames (the descent of the rule): from there the exact pose
                x1 = q[cols].copy()
                r = ffc.leg_ik_exact(q, s, tpos, tR, iters=200)
                if r > 1e-7:
                    r = leg_ik_air(q, s, tpos, tR, x1, 0.1 * G["opts"]["air_reg"])
            out[s] = (r, r > 1e-7)
            continue
        r = ffc.leg_ik_exact(q, s, tpos, tR, iters=200)
        soft = False
        if r > 1e-7:
            soft = True
            if air:
                r = leg_ik_air(q, s, tpos, tR, x0)
            else:  # on / near the floor: the library's limit-bound solve (three starts, least sole tilt)
                best = None
                for init in (q[cols].copy(), x0, G["q0_ref"][t, cols].copy()):
                    q[cols] = init
                    rr = ffc.leg_ik_soft(q, s, tpos, tR, stance, init)
                    key = (rr > 1e-6, G["soft_cost"] if rr <= 1e-6 else rr)
                    if best is None or key < best[0]:
                        best = (key, rr, q[cols].copy())
                r = best[1]
                q[cols] = best[2]
        out[s] = (r, soft)
    return out


def lowest_rel(R, s):
    """Height of the lowest sole point relative to the sole centre for the foot orientation R (<= 0)."""
    return float(((G["ends"][s] - G["cl"]) @ R[2]).min() - G["rad"][s][0])


def stance_phases_rules(low, heel, c, yaw, opts, dt):
    """ffc.stance_phases plus the heading criterion: contact, slow sole centre and slow heading; contact gaps of <= gap
    frames with < gap_xy motion and < gap_yaw turn merged; heel-off / heel strike cut; runs shorter than min_run
    dropped. Returns the stance mask, the mask before the min_run filter, the sole-centre speed and the yaw rate."""
    T = len(low)
    cs = savgol_filter(c, 9, 2, axis=0, mode="interp")
    v3 = np.linalg.norm(np.gradient(cs, dt, axis=0), axis=1)
    hr = savgol_filter(heel, 5, 2, deriv=1, axis=0, mode="interp")
    wz = np.abs(np.gradient(savgol_filter(yaw, 9, 2, mode="interp"), dt))
    contact = low < opts["contact"]
    st = contact & (v3 < opts["v_slow"])
    if opts["yaw_slow"] > 0:
        st &= wz < opts["yaw_slow"]
    rr = runs(st)
    for (a0, b0), (a1, b1) in zip(rr[:-1], rr[1:]):
        if (a1 - b0 - 1 <= opts["gap"] and contact[b0:a1 + 1].all() and np.linalg.norm(c[a1, :2] - c[b0, :2]) < opts["gap_xy"]
                and (opts["yaw_slow"] <= 0 or abs(yaw[a1] - yaw[b0]) < opts["gap_yaw"])):
            st[b0:a1 + 1] = True
    for a, b in runs(st):
        b1 = b
        while b1 > a and b1 < T - 1 and hr[b1] > opts["heel_rate"] and heel[b1] > opts["heel_off"]:
            b1 -= 1
        a1 = a
        while a1 < b1 and a1 > 0 and hr[a1] < -opts["heel_rate"] and heel[a1] > opts["heel_off"]:
            a1 += 1
        st[a:a1] = False
        st[b1 + 1:b + 1] = False
    raw = st.copy()
    for a, b in runs(st):
        if b - a + 1 < opts["min_run"]:
            st[a:b + 1] = False
    return st, raw, v3, wz


def find_flights(low, opts):
    """Flights of one foot: runs with the lowest sole point >= touch that rise to >= swing_min and end inside the clip.
    Returns (lift-off frame, apex frame, contact frame = first frame back under touch)."""
    T = len(low)
    out = []
    for a, b in runs(low >= opts["touch"]):
        if b >= T - 1 or low[a:b + 1].max() < opts["swing_min"]:
            continue
        out.append((max(a - 1, 0), a + int(np.argmax(low[a:b + 1])), b + 1))
    return out


def add_landings(cf, opts, T, reach_fn, more):
    """Rule 3, phases: every touchdown starts a pinned phase at its contact frame. Joined to the stance run that
    starts within land_join frames of contact (the foot on the floor in between); else a landing phase up to the first
    frame where the source's sole centre is slow (at least land_min frames). The source often touches with its toe
    before the pelvis is low enough for a flat foot: the contact frame is delayed (up to land_delay frames) to the
    first frame at which reach_fn(frame, pin xy, pin yaw, knee) holds, i.e. the leg reaches the flat foot at the
    phase's pin with the landing knee; `more` ({source contact frame: frames}) asks for a longer delay (found by an
    earlier pass: the descent cap could not be met). Returns the landings."""
    st, raw, low, v3 = cf["st"], cf["raw"], cf["low"], cf["v3"]
    contact = low < opts["contact"]
    detected = st.copy()
    lands = []
    for lo, apex, kc in find_flights(low, opts):
        horizon = min(T - 1, kc + opts["land_join"])
        on = kc
        while on < horizon and contact[on + 1]:
            on += 1  # last frame of the unbroken contact after the touchdown (inside the horizon)
        run = next(((r0, r1) for r0, r1 in runs(raw) if kc <= r0 <= on or r0 <= kc <= r1), None)
        if run is not None:
            k0, end = min(kc, run[0]), max(run[1], min(on, kc + opts["land_min"] - 1))
            created = not detected[run[0]:run[1] + 1].any()
            if created:  # a run too short for a stance phase: the landing phase holds its (median) pose
                detected[run[0]:run[1] + 1] = True
        else:
            slow = [t for t in range(kc, on + 1) if v3[t] < opts["v_slow"]]
            k0, end = kc, min(on, max(slow[0] if slow else kc, kc + opts["land_min"] - 1))
            created = True
        fr = np.arange(k0, end + 1)
        fr = fr[detected[fr]] if detected[fr].any() else fr[-1:]
        pin = (np.median(cf["c"][fr, :2], 0), float(np.median(cf["yaw"][fr])))
        knee = float(min(opts["land_knee"], np.degrees(cf["knee"][kc])))  # the source's own knee if it lands straighter
        delay = next((d for d in range(0, opts["land_delay"] + 1)
                      if k0 + d + opts["land_min"] - 1 <= max(end, min(on, k0 + d + opts["land_min"] - 1))
                      and reach_fn(k0 + d, pin[0], pin[1], knee)), 0)
        delay = min(max(delay, more.get(int(kc), 0)), opts["land_delay"])  # (more: the descent cap needed it later)
        k0 += delay
        end = max(end, min(on, k0 + opts["land_min"] - 1))
        st[k0:end + 1] = True
        lands.append(dict(liftoff=int(lo), apex=int(apex), contact=int(k0), src_contact=int(kc), end=int(end), delay=int(delay),
                          created=bool(created), apex_h=float(low[apex]), knee_req=knee))
    cf["detected"] = detected
    return lands


def blend_weights_rules(st, ramp, lands, opts):
    """ffc.blend_weights with landing approaches: per frame the phase index (or -1), weight, base frame and kind.
    A phase that starts with a touchdown gets an approach of up to land_flat + land_ramp frames before its contact
    frame (not before the lift-off, nor before the apex of a kick; it leaves the previous phase at least a third of
    the gap for its ramp out): position weight w (C2, 1 over the last land_still frames), orientation weight wR (C2,
    1 over the last land_flat frames). A landing phase without detected stance frames leaves
    its pin with the ATTRACT ramp (pose blended from the pin to the source, zero velocity at the pin)."""
    T = len(st)
    ph = runs(st)
    idx, w, base = np.full(T, -1), np.zeros(T), np.full(T, -1)
    kind, wR = np.zeros(T, int), np.zeros(T)
    land_at = {ld["contact"]: ld for ld in lands}
    n_app = []
    for k, (a, b) in enumerate(ph):
        gap_l = a if k == 0 else a - ph[k - 1][1] - 1
        if a in land_at:
            ld = land_at[a]
            n = min(opts["land_flat"] + opts["land_ramp"], gap_l if k == 0 else gap_l - min(ramp, gap_l // 3),
                    max(a - ld["liftoff"] - 1, 2))  # not before the lift-off
            if ld["apex_h"] >= opts["land_apex"]:  # a kick: not before its apex
                n = min(n, max(a - ld["apex"] - 1, 2))
            n_app.append(n)
        else:
            n_app.append(None)
    for k, (a, b) in enumerate(ph):
        idx[a:b + 1], w[a:b + 1], base[a:b + 1], kind[a:b + 1] = k, 1.0, np.arange(a, b + 1), RAMP
        gap_l = None if k == 0 else a - ph[k - 1][1] - 1
        gap_r = None if k + 1 == len(ph) else ph[k + 1][0] - b - 1
        if n_app[k] is not None:
            n_l = n_app[k]
            m = max(1, min(opts["land_flat"], n_l - 2))
            still = min(opts["land_still"], m)
            for j in range(1, n_l + 1):
                idx[a - j], base[a - j], kind[a - j] = k, a, APPROACH
                w[a - j] = 1.0 if j <= still else 1.0 - smootherstep((j - still) / (n_l - still + 1))
                wR[a - j] = 1.0 if j <= m else 1.0 - smootherstep((j - m) / (n_l - m + 1))
            land_at[a].update(phase=k, start=a - n_l, flat=m)
        else:
            n_l = ramp if gap_l is None else min(ramp, gap_l // 2)
            for j in range(1, n_l + 1):
                if a - j >= 0:
                    idx[a - j], w[a - j], base[a - j], kind[a - j] = k, 1.0 - smootherstep(j / (n_l + 1)), a, RAMP
        if gap_r is None:
            n_r = ramp
        elif n_app[k + 1] is not None:
            n_r = min(ramp, gap_r - n_app[k + 1])
        else:
            n_r = min(ramp, gap_r // 2)
        out_kind = ATTRACT if (a in land_at and land_at[a]["created"]) else RAMP
        for j in range(1, n_r + 1):
            if b + j < T:
                idx[b + j], w[b + j], base[b + j], kind[b + j] = k, 1.0 - smootherstep(j / (n_r + 1)), b, out_kind
    return ph, idx, w, base, kind, wR


def landing_height(h_ref, hb, m, hmin, opts, dt):
    """Height of the lowest sole point over a landing approach (frames a_L .. contact; h_ref: the source's, hb: the
    two frames before a_L, kept): closest to the source (least squares, jerk penalty) with h = 0 at contact, never
    under hmin (what the leg can reach with the pelvis where it is: the path may run along that bound but not into
    it), a frame-to-frame acceleration of <= land_acc from land_lead frames before the capped window to the frame
    after contact (so the foot neither meets the reach bound in a corner nor stops in one: it slows down before the
    capped window and before contact), and over the last m frames a descent of <= land_vz and h >= land_height at the
    start of that window (so the last 5 cm are inside it) where the swing is that high. The acceleration bound, the descent cap and
    the window height give way (heavily weighted slack, in that order of weight) where hmin leaves no room. Returns
    h, the largest slack of the descent cap (m per frame; 0: the rule is met) and of the acceleration (m per frame2)."""
    n = len(h_ref) - 1  # frames before contact
    vstep = 0.9 * opts["land_vz"] * dt
    # (the bound is land_acc, or the source's own acceleration at that frame where that is larger: the start of a
    # kick's retraction is not slowed down)
    astep = np.maximum(opts["land_acc"] * dt * dt, np.abs(np.diff(np.r_[hb[1], h_ref[:n], 0.0, 0.0], 2)))
    astep[n - m:] = opts["land_acc"] * dt * dt
    lead = max(n - m - opts["land_lead"], 0)  # the bound holds from land_lead frames before the capped window on
    top = min(opts["land_height"], 0.9 * float(np.max(h_ref)), 0.95 * vstep * m)
    x = cp.Variable(n + 1)
    sv, stop, sa = cp.Variable(m, nonneg=True), cp.Variable(nonneg=True), cp.Variable(n + 1 - lead, nonneg=True)
    full = cp.hstack([hb[0], hb[1], x, 0.0, 0.0])
    # the first frames of the approach stay on the source's path (weight 10 falling to 1 at the capped window)
    wt = np.r_[1.0 + 9.0 * (1.0 - np.arange(n - m) / max(n - m, 1)) ** 2, np.full(m, 0.05), 0.0] if n > m else np.r_[np.full(n, 0.05), 0.0]
    acc = cp.diff(cp.hstack([hb[1], x, 0.0]), 2)  # at a_L .. contact
    cons = [x[n] == 0, x >= np.maximum(hmin, 0.0), cp.diff(x[n - m:]) <= 0, cp.diff(x[n - m:]) >= -vstep - sv,
            x[n - m] + stop >= max(top, float(hmin[n - m])), cp.abs(acc[lead:]) <= astep[lead:] + sa]
    obj = (cp.sum(cp.multiply(wt, cp.square(x - h_ref))) + opts["land_smooth"] * cp.sum_squares(cp.diff(full, 3))
           + 100.0 * cp.sum(sv) + 10.0 * stop + 30.0 * cp.sum(sa))
    prob = ffc.solve_qp(cp.Problem(cp.Minimize(obj), cons))
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"landing height QP: {prob.status}")
    h = np.maximum(np.asarray(x.value), np.maximum(hmin, 0.0))
    h[n] = 0.0
    return h, float(max(0.0, np.max(sv.value))), float(max(0.0, np.max(sa.value)))


def offset_field(cf, delta, T, blend):
    """Placement offsets carried by the foot, per frame (dx, dy, dyaw): the phase's own offset inside a phase; held
    while the foot stays on the floor; between two phases joined on the floor a C2 blend over the gap; before a
    touchdown zero (the approach weight brings the foot onto the moved pin), decaying after the lift-off."""
    D = np.zeros((T, 3))
    ph = cf["ph"]
    if not len(ph) or not np.any(delta):
        return D
    land_k = {ld["phase"]: ld for ld in cf["lands"]}
    for k, (a, b) in enumerate(ph):
        D[a:b + 1] = delta[k]
    if 0 not in land_k:
        D[:ph[0][0]] = delta[0]
    for k, (a, b) in enumerate(ph):
        nxt = ph[k + 1][0] if k + 1 < len(ph) else T
        if nxt - b - 1 <= 0:
            continue
        gap = np.arange(b + 1, nxt)
        if k + 1 < len(ph) and (k + 1) not in land_k:
            D[gap] = delta[k] + smootherstep((gap - b) / (nxt - b))[:, None] * (delta[k + 1] - delta[k])
            continue
        lo = land_k[k + 1]["liftoff"] if k + 1 < len(ph) else next((r0 - 1 for r0, r1 in runs(cf["low"] >= cf["touch"]) if r0 > b), T)
        lo = max(lo, b)
        n = max(1, min(blend, nxt - lo - 1))
        D[gap] = delta[k] * (1.0 - smootherstep((gap - lo) / n))[:, None]
    return D


def place_target(s, k, t, cxy, yk):
    """Foot target (ankle position, orientation) of frame t for phase k pinned at (cxy, yk): the flat pin in the
    phase, the approach pose (flat, at its height, on its way to the pin) in the flat frames before a touchdown."""
    Rk = rz(yk)
    if G["place"][s]["st"][t]:
        return np.r_[cxy, 0.0] - Rk @ G["cl"], Rk
    w = G["place"][s]["w"][t]
    c = G["place"][s]["cS"][t].copy()
    c[:2] += w * (cxy - c[:2])
    c[2] = G["place"][s]["h"][t]
    return c - Rk @ G["cl"], Rk


def place_eval(args):
    """How far phase k of foot s is from reachable when pinned at offset (dx, dy, dyaw) from its source pin. Per frame
    of `order` the leg is solved exactly with the ankle limits opened; the frame's value (deg) is the ankle pitch /
    roll excess over their stance ranges (limits minus the margin; <= 0: reachable). Where the leg is too short for the
    pose the foot is raised (1 .. 16 cm) and the excess taken there: in a stance frame that is the same as the pelvis
    lowered, which the root drop does later; in a flat approach frame the raise counts when `reach` is set
    (place_reach deg per cm: the foot could not come down slowly). In a landing phase the knee's shortfall under the
    landing knee counts too, and in every frame the shortfall of the leg-leg clearance (1 mm like 1 deg). 1000 when
    another joint limit keeps the pose out of reach. Stops at the first frame whose
    value exceeds `cut` (None: all frames). Returns (largest value, per-frame values or None when stopped early,
    largest raise of an approach frame)."""
    s, k, dx, dy, dyaw, order, cut, reach = args
    cxy0, y0 = G["pin0"][s][k]
    cxy, yk = cxy0 + np.array([dx, dy]), y0 + dyaw
    cols = G["leg_cols"][s]
    lim = G["rng_stance"][s]
    ia = [LEG.index("ankle_pitch"), LEG.index("ankle_roll")]
    G["leg_rng"][s] = G["rng_open"][s]
    worst, vals, up_max = -np.inf, [], 0.0
    for t in order:
        qb = G["qbase"][t].copy()
        qb[:3] = G["root0"][t] + ffc.offset(t)
        tpos, tR = place_target(s, k, t, cxy, yk)
        v = 1000.0
        for up in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16):
            q = qb.copy()
            if ffc.leg_ik_exact(q, s, tpos + np.array([0.0, 0.0, up]), tR, iters=G["opts"]["place_iters"]) <= 1e-7:
                x = q[cols]
                v = float(np.degrees(max(np.max(lim[ia, 0] - x[ia]), np.max(x[ia] - lim[ia, 1]))))
                if not G["place"][s]["st"][t]:  # flat approach: the leg should reach the foot at its height
                    up_max = max(up_max, up)
                    if reach:
                        v = max(v, G["opts"]["place_reach"] * 100.0 * up)
                elif k in G["place"][s]["knee"]:  # landing phase: a bent knee to land on
                    v = max(v, G["place"][s]["knee"][k] - float(np.degrees(x[LEG.index("knee")])))
                gap = G["opts"]["leg_target"] - ffc.leg_dist(q)  # not into the other leg (1 mm like 1 deg)
                if gap > 0:
                    v = max(v, 1000.0 * gap)
                break
        vals.append(v)
        worst = max(worst, v)
        if cut is not None and v > cut:
            return worst, None, up_max
    return worst, np.array(vals), up_max


def limit_joint_acc_rules(q, q0, free, lo, hi, dt, half=6):
    """ffc.limit_joint_acc with the joint limits in the window problem: a joint that the clip holds on a stop (a
    chambered kick: knee, ankle) is not smoothed past it."""
    out = q.copy()
    T, n = q.shape
    bound = np.abs(np.diff(q0, 2, axis=0)).max(0) * (1 + 1e-9)
    done = []
    for j in range(n):
        over = np.flatnonzero(np.abs(np.diff(out[:, j], 2)) > bound[j]) + 1  # centre frames
        for t in over:
            if np.abs(out[t - 1, j] - 2 * out[t, j] + out[t + 1, j]) <= bound[j]:
                continue  # fixed by an earlier window
            a, b = t, t
            while a > 1 and free[a - 1, j] and t - a < half:
                a -= 1
            while b < T - 2 and free[b + 1, j] and b - t < half:
                b += 1
            if not free[t, j] or b - a < 2:
                continue
            x = cp.Variable(b - a + 1)
            full = cp.hstack([out[a - 1, j], x, out[b + 1, j]])
            prob = cp.Problem(cp.Minimize(cp.sum_squares(x - out[a:b + 1, j])),
                              [cp.abs(cp.diff(full, 2)) <= bound[j], x >= lo[j], x <= hi[j]])
            try:
                prob.solve(solver=cp.CLARABEL)
            except cp.error.SolverError:
                continue
            if prob.status not in ("optimal", "optimal_inaccurate"):
                continue
            out[a:b + 1, j] = np.clip(np.asarray(x.value), lo[j], hi[j])
            done.append((j, a, b))
    return out, done


def new_kinks(q, q0, glitch=3.0, reversal=4.0, tol=2):
    """One-frame kinks of the joint trajectories that the clip does not have (the definitions of
    check_reference_smoothness.py). glitch: a frame more than `glitch` deg off the mean of its two neighbours and more
    than 1.5 x the neighbours' own difference; reversal: the joint velocity changes sign with more than `reversal` deg
    per frame on both sides; new: the clip has none at that joint within +-tol frames. Returns [(kind, frame, joint)]."""
    out = []
    for kind in ("glitch", "reversal"):
        hits = []
        for x in (np.degrees(q0), np.degrees(q)):
            if kind == "glitch":
                dev = x[1:-1] - 0.5 * (x[:-2] + x[2:])
                m = (np.abs(dev) > glitch) & (np.abs(dev) > 1.5 * np.abs(x[2:] - x[:-2]))
            else:
                v = np.diff(x, axis=0)
                m = (v[:-1] * v[1:] < 0) & (np.minimum(np.abs(v[:-1]), np.abs(v[1:])) > reversal)
            hits.append([(int(t) + 1, int(j)) for t, j in np.argwhere(m)])
        out += [(kind, t, j) for t, j in hits[1] if not any(jb == j and abs(tb - t) <= tol for tb, jb in hits[0])]
    return out


def min_push_rules(args):
    """ffc.min_push with a longer range (a placement change can put a pinned foot in the path of the other foot)."""
    t, s, n = args
    return ffc.bisect(lambda e: ffc.leg_dist(ffc.pose(t, ffc.offset(t), (s, e * n))[0]) >= G["opts"]["leg_target"],
                      np.arange(0.004, 0.1201, 0.004), 14)


def reach_height(s, t, tpos, tR, rng, knee, none=0.2):
    """Lowest height (above tpos) at which the foot pose is reachable in frame t inside the joint ranges `rng` with the
    knee >= `knee` deg (current root schedule); 0 when tpos itself is, `none` when no height up to 20 cm is. For the
    approach frames of a touchdown: the pelvis may still be too high for the leg to have the foot near the floor."""
    cols = G["leg_cols"][s]
    G["leg_rng"][s] = rng

    def ok(h):
        q = G["qbase"][t].copy()
        q[:3] = G["root0"][t] + ffc.offset(t)
        r = ffc.leg_ik_exact(q, s, tpos + np.array([0.0, 0.0, h]), tR, iters=200)
        return r <= 1e-7 and q[cols[LEG.index("knee")]] >= np.radians(knee)

    h = ffc.bisect(ok, np.arange(0.01, 0.2001, 0.01), 8)
    return none if np.isnan(h) else h


def leg_ik_floor(q, s, tpos, tR, anchor, cont):
    """The library's limit-bound floor solve for a foot outside its pinned phases (kept hard: the target's lowest sole
    end point, the heading, no sole point under the floor; soft: sole pitch / roll), tied to `anchor` (the mean of the
    neighbouring frames' leg) with weight `cont` per rad, so that of several limit-bound solutions the one on the
    neighbours' branch is taken and the leg moves continuously. Returns the hard residual."""
    m, d = G["m"], G["d"]
    cols = G["leg_cols"][s]
    lo, hi = G["leg_rng"][s][:, 0], G["leg_rng"][s][:, 1]
    ws = G["opts"]["soft_w"]
    ends = G["ends"][s]
    zt = (tpos + ends @ tR.T)[:, 2]
    wt = np.exp(-(zt - zt.min()) / 0.002)
    piv = (wt / wt.sum()) @ ends
    ptgt = tpos + tR @ piv
    xa = np.clip(anchor, lo + 1e-9, hi - 1e-9)

    def res(x):
        q[cols] = x
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        f = foot_state(d, s)
        rv = Rot.from_matrix(tR.T @ f["R"]).as_rotvec()
        pos = f["p"] + f["R"] @ piv - ptgt
        pen = 30.0 * max(0.0, -f["bottom"].min())
        return np.r_[30.0 * pos, 30.0 * rv[2], ws * 0.1 * rv[0], ws * 0.1 * rv[1], 30.0 * pen, cont * (x - xa)]

    sol = least_squares(res, xa, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=600)
    q[cols] = sol.x
    r = res(sol.x)
    return max(np.abs(r[:3]).max(), np.abs(r[3]), np.abs(r[6])) / 30.0


def settle_leg(q, qprev, qnext, t, s, target):
    """_settle_leg, unless the re-solved leg would be closer to the other leg than the swing-foot push target (and
    closer than it was)."""
    x = _settle_leg(q, qprev, qnext, t, s, target)
    if x is None:
        return None
    qq = q.copy()
    qq[G["leg_cols"][s]] = x
    d_new = ffc.leg_dist(qq)
    if d_new < G["opts"]["leg_target"] - 5e-5 and d_new < ffc.leg_dist(q) - 1e-9:
        return None
    return x


def _settle_leg(q, qprev, qnext, t, s, target):
    """One leg of one frame outside its pinned phases, against its two neighbours (Gauss-Seidel step of the branch
    settling): where the leg is on its target, the exact solve again from the neighbours' mean, taken if it lands
    nearer to them (the same pose on the neighbours' branch); where it is not (limit-bound), the pose from the
    neighbours' side if it is in reach from there, else the limit-bound solve tied to the neighbours' mean (floor
    solve near the floor, air solve above air_min). Returns the new leg joints or None."""
    tpos, tR, stance = target
    if stance:
        return None
    cols, body = G["leg_cols"][s], G["ankle"][s]
    G["leg_rng"][s] = G["rng_t"][s][t]
    lo, hi = G["leg_rng"][s][:, 0], G["leg_rng"][s][:, 1]
    cur = q[cols].copy()
    anchor = np.clip(0.5 * (qprev[cols] + qnext[cols]), lo, hi)
    d = kin(q)
    perr = np.linalg.norm(d.xpos[body] - tpos)
    rerr = Rot.from_matrix(d.xmat[body].reshape(3, 3) @ tR.T).magnitude()
    knee_ok = np.radians(G["opts"]["knee_ok"]) - 1e-9
    ik = LEG.index("knee")
    qq = q.copy()
    qq[cols] = anchor
    r = ffc.leg_ik_exact(qq, s, tpos, tR, iters=200)
    if r <= 1e-7 and (qq[cols[ik]] >= knee_ok or qq[cols[ik]] >= cur[ik]):
        if perr > 1e-6 or rerr > 1e-5 or np.abs(qq[cols] - anchor).max() < np.abs(cur - anchor).max() - 1e-4:
            return qq[cols].copy()
        return None
    if perr <= 1e-6 and rerr <= 1e-5:
        return None  # on its target, and no nearer solution from the neighbours' side
    if G["kind_t"][s][t] == APPROACH and G["wR_t"][s][t] >= 1.0:
        return None  # flat approach frames (the descent of the rule) keep the pose of their own solve
    qq[cols] = anchor
    if ((tpos + G["ends"][s] @ tR.T)[:, 2] - G["rad"][s]).min() > G["opts"]["air_min"]:
        leg_ik_air(qq, s, tpos, tR, anchor, G["opts"]["settle_air"])
    elif leg_ik_floor(qq, s, tpos, tR, anchor, G["opts"]["settle_reg"]) > 1e-6:
        return None  # (the tied solve must keep the hard part)
    if qq[cols[ik]] < knee_ok and qq[cols[ik]] < cur[ik]:
        return None
    return qq[cols].copy()


# ----------------------------------------------------------------------------------------------------------------------
def main(argv=None, _delay=None, _cache=None):
    """_delay: {side: {source contact frame: frames}} landing delays found by an earlier pass (see section 2);
    _cache: {(side, first frame, last frame): (placement change, tier-1 flag)} of that pass, so that only the phases
    that the new delay changes are searched again."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("motion")
    ap.add_argument("out")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--train-mjcf", default=ffc.TRAIN_MJCF, help="model for the kinematics and the collision shapes")
    ap.add_argument("--conv-mjcf", default=ffc.CONV_MJCF, help="model the clip's body arrays were converted with")
    ap.add_argument("--urdf", default=ffc.URDF, help="joint velocity limits")
    # ---- rule 2: stance ----
    ap.add_argument("--contact", type=float, default=0.015, help="stance: lowest sole point below this (m)")
    ap.add_argument("--v-slow", type=float, default=0.25,
                    help="stance: SG9 sole-centre 3-D speed below this (m/s; as measure_reference_feet.py; fix_feet_com: 0.15)")
    ap.add_argument("--yaw-slow", type=float, default=60.0, help="stance: SG9 heading rate below this (deg/s; 0: off)")
    ap.add_argument("--gap", type=int, default=8, help="merge stance runs separated by <= this many contact frames")
    ap.add_argument("--gap-xy", type=float, default=0.03, help="... if the sole centre moved less than this (m)")
    ap.add_argument("--gap-yaw", type=float, default=8.0, help="... and the heading turned less than this (deg)")
    ap.add_argument("--min-run", type=int, default=6, help="drop stance runs shorter than this (frames)")
    ap.add_argument("--heel-rate", type=float, default=0.0015, help="heel-off / heel-strike: heel rate (m per frame)")
    ap.add_argument("--heel-off", type=float, default=0.003, help="heel-off / heel-strike: heel height above (m)")
    ap.add_argument("--ramp", type=int, default=12, help="C2 blend from the pinned to the original foot pose (frames)")
    ap.add_argument("--lift-smooth", type=float, default=300.0, help="jerk weight of the penetration lift")
    ap.add_argument("--leg-clearance", type=float, default=0.004, help="left-right leg capsules, swing foot pushed (m)")
    ap.add_argument("--leg-keep", type=float, default=0.01,
                    help="... and under the clip's own closest leg-leg approach, counted up to this (m)")
    ap.add_argument("--push-smooth", type=float, default=3000.0, help="jerk weight of the swing-foot push")
    # ---- rule 3: landing ----
    ap.add_argument("--landing", type=int, default=1, choices=(0, 1),
                    help="rule 3 (landing phases, flat slow approach, ankle margin, nearest reachable placement); 0: the "
                         "stance-only pipeline of fix_feet_com")
    ap.add_argument("--touch", type=float, default=0.005, help="flight: lowest sole point at or above this (m)")
    ap.add_argument("--swing-min", type=float, default=0.03, help="a flight that rises at least this ends in a touchdown (m)")
    ap.add_argument("--land-join", type=int, default=25,
                    help="a touchdown is joined to the stance run that starts within this many frames; else its landing "
                         "phase ends at the first slow frame of the source within them")
    ap.add_argument("--land-min", type=int, default=5, help="shortest landing phase (frames)")
    ap.add_argument("--land-lead", type=int, default=6,
                    help="the acceleration bound of the approach height holds from this many frames before the capped window on")
    ap.add_argument("--land-delay", type=int, default=8,
                    help="the contact frame of a touchdown may be this many frames after the source's first touch: the "
                         "first frame at which the leg reaches a flat foot at the pin with the landing knee (the source "
                         "touches with its toe before the pelvis is low enough for a flat foot)")
    ap.add_argument("--land-flat", type=int, default=8, help="frames before contact with the sole flat and the descent capped")
    ap.add_argument("--land-ramp", type=int, default=16, help="frames before those over which the foot turns flat and moves over the pin")
    ap.add_argument("--land-still", type=int, default=2, help="frames before contact with the sole centre over the pin (no horizontal motion)")
    ap.add_argument("--land-apex", type=float, default=0.15, help="a swing that rises this high is a kick: its approach starts after the apex (m)")
    ap.add_argument("--land-knee", type=float, default=20.0,
                    help="knee at least this bent through a landing phase (deg; the source's own at contact if straighter): "
                         "counted in the placement search")
    ap.add_argument("--land-vz", type=float, default=0.5, help="largest descent of the lowest sole point in them (m/s)")
    ap.add_argument("--land-height", type=float, default=0.05, help="lowest sole point at the start of that window (m)")
    ap.add_argument("--land-smooth", type=float, default=30.0, help="jerk weight of the approach height")
    ap.add_argument("--approach-log", action="store_true", help="print the approach height table of every touchdown")
    ap.add_argument("--land-delay-start", nargs="*", default=[], metavar="SIDE:FRAME:N",
                    help="start the contact-delay search of a touchdown (side, source contact frame) at N frames (a rebuild "
                         "with the delays of an earlier build's log skips its restarts)")
    ap.add_argument("--land-acc", type=float, default=10.0,
                    help="largest frame-to-frame acceleration of the approach height, the stop at contact included (m/s2)")
    ap.add_argument("--reach-margin", type=float, default=2.0,
                    help="approach reach bound: the hip joints stay this far inside their limits on it (deg)")
    ap.add_argument("--settle-reg", type=float, default=0.02,
                    help="branch settling: weight tying a limit-bound leg to the mean of its neighbouring frames (per rad)")
    ap.add_argument("--settle-air", type=float, default=0.15,
                    help="... for a foot in the air (m of pose error per rad: nothing rests on a limit-bound pose in the air)")
    ap.add_argument("--settle-sweeps", type=int, default=6, help="branch settling: forward / backward sweeps (0: off)")
    ap.add_argument("--air-reg", type=float, default=0.01, help="air solve: weight tying the leg joints to their start (m per rad)")
    ap.add_argument("--air-min", type=float, default=0.02,
                    help="a foot target this far above the floor is solved as a foot in the air where its pose is out of reach (m)")
    ap.add_argument("--ankle-margin", type=float, default=2.0,
                    help="ankle pitch / roll kept this far inside their limits in stance and landing (deg)")
    ap.add_argument("--place-move", type=float, default=200.0, help="largest placement move of a phase (mm)")
    ap.add_argument("--place-turn", type=float, default=60.0, help="largest placement turn of a phase (deg)")
    ap.add_argument("--place-step", type=float, nargs=2, default=[10.0, 3.0], help="placement search grid (mm, deg)")
    ap.add_argument("--place-unit", type=float, nargs=2, default=[10.0, 4.0],
                    help="size of a placement change: this many mm count like this many deg")
    ap.add_argument("--place-reach", type=float, default=1.0,
                    help="placement search: a flat approach frame whose foot the leg cannot have at its height counts this "
                         "much (deg, or units of the size of a change) per cm it has to stay above it")
    ap.add_argument("--place-blend", type=int, default=12, help="a placement offset decays over this many frames after lift-off")
    ap.add_argument("--place-iters", type=int, default=60, help="leg-solve iterations in the placement search")
    # ---- largebox options: CoM / ZMP shift, torso-thigh lift, arms ----
    ap.add_argument("--com-shift", action="store_true", help="backward root shift for the CoM / ZMP in the stoops (largebox)")
    ap.add_argument("--arms", type=int, default=1, choices=(0, 1),
                    help="clearance of the arms (elbow / wrist / hand geoms): >= --self-clearance from legs, pelvis, torso and "
                         "the other arm, >= --hand-clearance above the floor; smallest change of shoulder pitch / roll and elbow")
    ap.add_argument("--com-margin", type=float, default=0.04)
    ap.add_argument("--com-margin-step", type=float, default=0.02)
    ap.add_argument("--hold-min", type=int, default=10)
    ap.add_argument("--zmp-iters", type=int, default=5)
    ap.add_argument("--zmp-margin", type=float, default=0.015)
    ap.add_argument("--zmp-worse", type=float, default=0.005)
    ap.add_argument("--zmp-tol", type=float, default=0.002)
    ap.add_argument("--zmp-trust", type=float, default=0.08)
    ap.add_argument("--zmp-stoops", type=int, nargs=2, default=None, help="largebox: 104 210")
    ap.add_argument("--shift-zone", type=int, nargs=2, default=None, help="largebox: 112 198")
    ap.add_argument("--keep-carry", type=int, nargs=2, default=None, help="largebox: 113 197")
    ap.add_argument("--shift-area", type=float, default=1.0)
    ap.add_argument("--shift-accw", type=float, default=20.0)
    ap.add_argument("--shift-jerkw", type=float, default=0.05)
    ap.add_argument("--com-tol", type=float, default=0.0005)
    ap.add_argument("--max-shift", type=float, default=0.20)
    ap.add_argument("--shift-smooth", type=float, default=3e4, help="jerk weight of the root schedules")
    ap.add_argument("--shift-ramp", type=int, default=40, help="longest ramp in / out of a root schedule (frames)")
    ap.add_argument("--shift-acc", type=float, default=1.0)
    ap.add_argument("--trunk-min", type=float, default=-1.0, help="torso / thigh capsules at least this far apart (m; largebox 0.001)")
    ap.add_argument("--trunk-keep", type=float, default=-1.0, help="... and not closer than the clip's below this (m; largebox 0.003)")
    ap.add_argument("--trunk-tol", type=float, default=0.0005)
    ap.add_argument("--load-aim", type=float, default=0.005)
    ap.add_argument("--load-w", type=float, default=300.0)
    ap.add_argument("--hand-clearance", type=float, default=0.025)
    ap.add_argument("--hand-aim", type=float, default=0.0275)
    ap.add_argument("--self-clearance", type=float, default=0.004)
    ap.add_argument("--arm-reg", type=float, default=0.3)
    ap.add_argument("--hand-smooth", type=float, default=3e3)
    ap.add_argument("--arm-smooth", type=float, default=2.0)
    # ---- reach, jitter, clean-up ----
    ap.add_argument("--soft-w", type=float, default=0.01, help="weight of sole pitch / roll in the limit-bound leg solve")
    ap.add_argument("--flat-tol", type=float, default=1.0, help="sole tilt allowed in stance before a pin is adjusted (deg)")
    ap.add_argument("--pin-yaw", type=float, default=6.0, help="--landing 0: largest pin turn for a limit-bound phase (deg)")
    ap.add_argument("--pin-lat", type=float, default=10.0, help="--landing 0: largest lateral pin move (mm)")
    ap.add_argument("--knee-min", type=float, default=10.0, help="IK keeps the knee bent at least this much (deg)")
    ap.add_argument("--knee-ok", type=float, default=13.0,
                    help="knee kept at least this bent (deg), or as bent as the clip's straightest frame if that is less; "
                         "the root drops by the smallest smooth amount where a leg cannot reach its target otherwise")
    ap.add_argument("--z-acc", type=float, default=1.0, help="largest acceleration of the root lift / drop (m/s2)")
    ap.add_argument("--root-acc", type=float, default=1.0,
                    help="rule 4: cap on the root's frame-to-frame acceleration per axis (m/s2; 0: off). On top of the trend "
                         "1 m/s2 smooths a slow clip about as much as fix_feet_com's plain 4 m/s2 did (largebox)")
    ap.add_argument("--root-acc-trend", type=int, default=11,
                    help="rule 4: the cap applies to the root's acceleration on top of its own smooth motion (Savitzky-Golay "
                         "of this many frames, order 3), so a bounce or a kick is not flattened; 0: to the acceleration "
                         "itself (fix_feet_com; fine for a slow clip like largebox)")
    ap.add_argument("--pelvis-acc", type=float, default=65.0,
                    help="rule 4: cap on the pelvis's frame-to-frame angular acceleration (rad/s2; 0: off)")
    ap.add_argument("--acc-clean", type=int, default=1, help="joint-space acceleration clean-up (1) or not (0)")
    ap.add_argument("--workers", type=int, default=min(16, mp.cpu_count()))
    ap.add_argument("--schedule-out", default=None)
    ap.add_argument("--report", default=None, help="JSON with the phases, touchdowns, placement changes and self-checks")
    ap.add_argument("--phases-only", action="store_true", help="print the stance phases and touchdowns and stop")
    a = ap.parse_args(argv)
    rules = bool(a.landing)  # rule 3 on: landing phases, ankle margin, nearest reachable placement
    if _delay is None and a.land_delay_start:
        _delay = {}
        for item in a.land_delay_start:
            side, frame, nfr = item.split(":")
            _delay.setdefault(side, {})[int(frame)] = int(nfr)
    a.no_shift = not a.com_shift
    if a.com_shift and None in (a.zmp_stoops, a.shift_zone, a.keep_carry):
        ap.error("--com-shift needs --keep-carry, --shift-zone and --zmp-stoops (the clip's stoop frames)")

    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "scripts"))
    from limit_wbt_motion_joint_velocity import BODY_KEYS, forward_kinematics  # noqa: E402

    t_start = time.time()
    with np.load(a.motion, allow_pickle=False) as f:
        src = {k: np.array(f[k]) for k in f.files}
    q0 = src["joint_pos"]
    T = len(q0)
    dt = 1.0 / float(np.asarray(src["fps"]).reshape(-1)[0])
    if a.keep_carry is None:
        a.keep_carry, a.shift_zone, a.zmp_stoops = [0, T - 1], [-1, T], [-1, T]  # no stoop frames
    names_src = [str(n) for n in src["joint_names"]]
    knee0 = np.degrees(min(q0[:, 7 + names_src.index(f"{s}_knee_joint")].min() for s in SIDES))
    if knee0 < a.knee_ok + 0.5:  # the clip itself straightens the knee further than the guard: guard at the clip's
        a.knee_ok = float(np.floor(2 * (knee0 - 0.5)) / 2)
        a.knee_min = min(a.knee_min, a.knee_ok - 3.0)
        print(f"[rules] the clip's straightest knee is {knee0:.1f} deg: knee guard {a.knee_ok:.1f} deg, IK bound {a.knee_min:.1f} deg")
    opts = dict(contact=a.contact, v_slow=a.v_slow, gap=a.gap, gap_xy=a.gap_xy, min_run=a.min_run, soft_w=a.soft_w,
                heel_rate=a.heel_rate, heel_off=a.heel_off, leg_target=a.leg_clearance, knee_min=a.knee_min,
                com_margin=a.com_margin, com_tol=a.com_tol, max_shift=a.max_shift, self_ik=a.self_clearance,
                arm_reg=a.arm_reg, knee_ok=a.knee_ok, trunk_tol=a.trunk_tol, load_aim=a.load_aim, load_w=a.load_w,
                shift_acc=a.shift_acc, zmp_trust=a.zmp_trust, shift_area=a.shift_area, shift_accw=a.shift_accw,
                shift_jerkw=a.shift_jerkw,
                yaw_slow=np.radians(a.yaw_slow), gap_yaw=np.radians(a.gap_yaw), touch=a.touch, swing_min=a.swing_min,
                land_join=a.land_join, land_min=a.land_min, land_flat=a.land_flat, land_vz=a.land_vz,
                land_height=a.land_height, land_smooth=a.land_smooth, place_iters=a.place_iters, place_reach=a.place_reach, air_min=a.air_min, air_reg=a.air_reg,
                land_delay=a.land_delay, land_knee=a.land_knee, land_acc=a.land_acc, settle_reg=a.settle_reg, settle_air=a.settle_air, land_lead=a.land_lead,
                land_ramp=a.land_ramp, land_still=a.land_still, land_apex=a.land_apex)
    ffc.setup(src, str(repo / a.train_mjcf), opts)
    names = G["names"]
    G["q0_ref"] = q0.copy()
    G["tau0"] = np.array([ffc.wp_torque(q0[t]) for t in range(T)])  # signed static waist-pitch torque of the clip
    G["s"], G["dz"], G["up"], G["u"] = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros((T, 3))
    trunk0 = np.array([ffc.trunk_dist(q0[t]) for t in range(T)])
    G["trunk_req"] = np.maximum(a.trunk_min, np.minimum(a.trunk_keep, trunk0))
    G["q0_arm"] = None  # per frame below
    if a.root_acc > 0 and a.root_acc_trend > 0:  # jitter = what the root does on top of its own smooth motion
        trend = savgol_filter(q0[:, :3], a.root_acc_trend, 3, axis=0, mode="interp")
        G["root0"] = trend + ffc.cap_root_acc(q0[:, :3] - trend, a.root_acc, dt)
    else:
        G["root0"] = ffc.cap_root_acc(q0[:, :3], a.root_acc, dt) if a.root_acc > 0 else q0[:, :3].copy()
    if a.pelvis_acc > 0:
        q0c, turn = ffc.cap_pelvis_wobble(q0, a.pelvis_acc, dt)
    else:
        q0c, turn = q0.copy(), np.zeros(T)
    wcols = [G["qi"][f"waist_{j}_joint"] for j in ("yaw", "roll", "pitch")]
    dr = G["root0"] - q0[:, :3]
    print(f"[feet] pelvis wobble cap {a.pelvis_acc:.0f} rad/s2: frames {np.flatnonzero(turn > 0).tolist()} turned by up to "
          f"{np.degrees(turn.max()):.3f} deg (waist yaw / roll / pitch change up to "
          f"{np.round(np.degrees(np.abs(q0c[:, wcols] - q0[:, wcols]).max(0)), 3).tolist()} deg; torso orientation kept)")
    print(f"[feet] root jitter cap {a.root_acc:.1f} m/s2" + (f" (on top of the SG{a.root_acc_trend} trend)" if a.root_acc_trend > 0 else "")
          + f": {int((np.abs(dr).max(1) > 1e-12).sum())} frames moved, max "
          f"{np.abs(dr).max() * 1000:.2f} mm (x/y/z {np.round(np.abs(dr).max(0) * 1000, 2)}); root acc max "
          f"{np.round(np.abs(np.diff(q0[:, :3], 2, axis=0)).max(0) / dt**2, 1)} -> "
          f"{np.round(np.abs(np.diff(G['root0'], 2, axis=0)).max(0) / dt**2, 1)} m/s2")

    def pool():
        sys.stdout.flush()  # (a forked worker must not inherit unwritten log lines)
        return mp.get_context("fork").Pool(a.workers)  # forked after G is updated: workers see the current state

    def pmap(fn, items):
        with pool() as p:
            return p.map(fn, items)

    rng0 = {s: G["leg_rng"][s].copy() for s in SIDES}
    mar = np.zeros((6, 2))
    mar[[LEG.index("ankle_pitch"), LEG.index("ankle_roll")]] = np.radians(a.ankle_margin) * np.array([1.0, -1.0])
    G["rng_stance"] = {s: rng0[s] + mar for s in SIDES}
    G["rng_open"] = {s: rng0[s].copy() for s in SIDES}  # ankle limits opened (placement search)
    for s in SIDES:
        G["rng_open"][s][[LEG.index("ankle_pitch"), LEG.index("ankle_roll")]] = [-1.5, 1.5]
    hipm = np.zeros((6, 2))  # --reach-margin on the hip joints (approach reach bound)
    hipm[[LEG.index(j) for j in ("hip_pitch", "hip_roll", "hip_yaw")]] = np.radians(a.reach_margin) * np.array([1.0, -1.0])

    def flat_reach(s, t, cxy, yk, knee):
        """Does the leg reach the flat foot at (cxy, yk) on the floor in frame t (jitter-capped root, ankle limits
        opened) with the knee at least `knee` deg bent?"""
        Rk = rz(yk)
        q = q0c[t].copy()
        q[:3] = G["root0"][t]
        G["leg_rng"][s] = G["rng_open"][s]
        r = ffc.leg_ik_exact(q, s, np.r_[cxy, 0.0] - Rk @ G["cl"], Rk, iters=200)
        G["leg_rng"][s] = rng0[s]
        return r <= 1e-7 and np.degrees(q[G["leg_cols"][s][LEG.index("knee")]]) >= knee

    # ---- 1. original feet, stance phases (and landings), pinned poses, ramps ----
    F0 = {s: [] for s in SIDES}
    for t in range(T):
        d = kin(q0[t])
        for s in SIDES:
            F0[s].append(foot_state(d, s))
    clipf, G["pins"], G["phase_runs"], G["pin_off"] = {}, {}, {}, {}
    G["pin0"], G["delta"] = {}, {}
    print(f"[feet] {a.motion}: {T} frames")
    for s in SIDES:
        cf = dict(low=np.array([f["bottom"].min() for f in F0[s]]), heel=np.array([f["bottom"][G["heel_pts"]].min() for f in F0[s]]),
                  c=np.array([f["c"] for f in F0[s]]), yaw=np.unwrap(np.array([f["yaw"] for f in F0[s]])),
                  R=np.array([f["R"] for f in F0[s]]), p=np.array([f["p"] for f in F0[s]]), touch=a.touch,
                  knee=q0[:, G["leg_cols"][s][LEG.index("knee")]])
        if rules or a.yaw_slow > 0:
            cf["st"], cf["raw"], cf["v3"], cf["wz"] = stance_phases_rules(cf["low"], cf["heel"], cf["c"], cf["yaw"], opts, dt)
        else:
            cf["st"], cf["v3"] = ffc.stance_phases(cf["low"], cf["heel"], cf["c"], opts, dt)
        cf["detected"] = cf["st"].copy()
        cf["lands"] = add_landings(cf, opts, T, lambda t, cxy, yk, kn, s=s: flat_reach(s, t, cxy, yk, kn),
                                   (_delay or {}).get(s, {})) if rules else []
        if rules:
            cf["ph"], cf["idx"], cf["w"], cf["base"], cf["kind"], cf["wR"] = blend_weights_rules(cf["st"], a.ramp, cf["lands"], opts)
            cf["lands"] = [ld for ld in cf["lands"] if "phase" in ld]  # (a touchdown inside a phase is not a landing)
        else:
            cf["ph"], cf["idx"], cf["w"], cf["base"] = ffc.blend_weights(cf["st"], a.ramp)
            cf["kind"], cf["wR"] = (cf["idx"] >= 0).astype(int), np.zeros(T)
        clipf[s] = cf
        G["phase_runs"][s] = cf["ph"]
        pins = []
        for p0, p1 in cf["ph"]:  # pin: medians over the detected stance frames; a landing phase without any: its last frame
            fr = np.arange(p0, p1 + 1)
            fr = fr[cf["detected"][fr]] if cf["detected"][fr].any() else fr[-1:]
            pins.append((np.median(cf["c"][fr, :2], 0), float(np.median(cf["yaw"][fr]))))
        G["pins"][s] = pins
        G["pin0"][s] = [(p[0].copy(), p[1]) for p in pins]
        G["delta"][s] = np.zeros((len(pins), 3))
        G["pin_off"][s] = [(0.0, 0.0) for _ in cf["ph"]]
        land_at = {ld["contact"]: ld for ld in cf["lands"]}
        print(f"  {s} stance phases: " + ", ".join(f"{p0}-{p1}" + ("L" if p0 in land_at else "") for p0, p1 in cf["ph"])
              + f" ({int(cf['st'].sum())} frames)" + ("; L: starts with a touchdown" if land_at else ""))
        for (p0, p1), (cxy, yk) in zip(cf["ph"], G["pins"][s]):
            sl = slice(p0, p1 + 1)
            print(f"    {p0:3d}-{p1:3d}: original sole-centre drift from the pin max "
                  f"{np.linalg.norm(cf['c'][sl, :2] - cxy, axis=1).max() * 100:.1f} cm, yaw {np.degrees(cf['yaw'][sl].min() - yk):+.1f}.."
                  f"{np.degrees(cf['yaw'][sl].max() - yk):+.1f} deg from the pin, lowest point {cf['low'][sl].min() * 1000:.1f}.."
                  f"{cf['low'][sl].max() * 1000:.1f} mm, heel up to {cf['heel'][sl].max() * 1000:.1f} mm")
        for ld in cf["lands"]:
            tl = tilt_total(cf["R"][ld["src_contact"]])
            print(f"    touchdown at {ld['src_contact']} (lift-off {ld['liftoff']}, apex {ld['apex']} at {ld['apex_h'] * 100:.1f} cm): "
                  f"source sole tilt {tl:.1f} deg, sole-centre speed {cf['v3'][ld['src_contact']]:.2f} m/s; "
                  + (f"landing phase {ld['contact']}-{ld['end']}" if ld["created"] else f"joined to the stance phase up to {ld['end']}")
                  + (f" (contact {ld['delay']} frames after the source's first touch: a flat foot is out of the leg's reach before)"
                     if ld["delay"] else "")
                  + f", approach from {ld['start']} (flat over the last {ld['flat']} frames)")
    if a.phases_only:
        return 0
    G["push"] = {s: np.zeros((T, 3)) for s in SIDES}
    if rules:  # leg clearance: also no closer than the clip's own closest approach (counted up to --leg-keep)
        legmin0 = min(ffc.leg_dist(x) for x in q0)
        a.leg_clearance = max(a.leg_clearance, min(legmin0, a.leg_keep))
        G["opts"]["leg_target"] = a.leg_clearance
        print(f"  leg clearance: the clip's closest approach is {legmin0 * 1000:.1f} mm; a swing foot is pushed away under {a.leg_clearance * 1000:.1f} mm")
    if rules:
        ffc.solve_legs = solve_legs_rules

    def rebuild_targets(verbose=False):
        """Foot targets from the pins (stance: flat at the pin; ramps: the clip's sole centre plus the offset that takes
        it onto the pin at the phase's end frame, scaled by the weight, so the foot leaves / reaches the pin with the
        clip's own motion; orientation: on the ramp out the turn of that end frame, scaled, on top of the clip's own
        heel rise; on the ramp in a slerp from the clip's orientation to the flat pin) and the penetration lift outside
        stance. Rule 3: the clip's foot is first moved by the carried placement offsets; an approach frame is the
        clip's pose turned towards the flat pin (wR), its sole centre drawn to the pin (w) and its lowest point at the
        approach height; a landing phase's ramp out blends the pose from the pin to the clip (zero velocity at the pin)."""
        foot_T, lift = {}, {}
        G["place"] = {}
        for s in SIDES:
            cf = clipf[s]
            dr = G["root0"] - q0[:, :3]  # the root-jitter cap, applied to the whole body: feet outside stance move with it
            cS, RS, pS = cf["c"], cf["R"], cf["p"]
            if rules:
                D = offset_field(cf, G["delta"][s], T, a.place_blend)
                mv = np.flatnonzero(np.any(D != 0, axis=1))
                if len(mv):
                    cS, RS, pS = cS.copy(), RS.copy(), pS.copy()
                    for t in mv:
                        RS[t] = rz(D[t, 2]) @ cf["R"][t]
                        cS[t, :2] = cf["c"][t, :2] + D[t, :2]
                        pS[t] = cS[t] - RS[t] @ G["cl"]
                G["pins"][s] = [(c0 + G["delta"][s][k, :2], y0 + G["delta"][s][k, 2]) for k, (c0, y0) in enumerate(G["pin0"][s])]
                cf["D"] = D
            P, R = pS + dr, RS.copy()
            app = np.zeros(T, bool)
            for t in range(T):
                k = cf["idx"][t]
                if k < 0:
                    continue
                pk, Rk = ffc.pin_pose(s, k, *G["pin_off"][s][k])
                ck, tb, w = pk + Rk @ G["cl"], cf["base"][t], cf["w"][t]
                if cf["kind"][t] == APPROACH:
                    app[t] = True
                    R[t] = RS[t] @ Rot.from_rotvec(cf["wR"][t] * Rot.from_matrix(RS[t].T @ Rk).as_rotvec()).as_matrix()
                    c = cS[t] + dr[t]
                    c[:2] += w * (ck[:2] - c[:2])
                    P[t] = c - R[t] @ G["cl"]  # height set below
                elif cf["kind"][t] == ATTRACT and t > tb:
                    R[t] = Rk @ Rot.from_rotvec((1.0 - w) * Rot.from_matrix(Rk.T @ RS[t]).as_rotvec()).as_matrix()
                    P[t] = ck + (1.0 - w) * (cS[t] + dr[t] - ck) - R[t] @ G["cl"]
                elif rules and t != tb:
                    # ramp in / out with rule 3 on: the pose is blended between the clip and the pin (C2 weight), so the
                    # foot reaches and leaves its pin with zero velocity (fix_feet_com's ramp carries the clip's own
                    # velocity at the phase's end frame: a step in the foot velocity, up to --v-slow, that the knee takes)
                    R[t] = RS[t] @ Rot.from_rotvec(w * Rot.from_matrix(RS[t].T @ Rk).as_rotvec()).as_matrix()
                    P[t] = cS[t] + dr[t] + w * (ck - cS[t] - dr[t]) - R[t] @ G["cl"]
                else:
                    if t > tb:  # ramp out (heel-off): the base frame's turn, scaled, on top of the clip's own heel rise
                        Dw = Rot.from_rotvec(w * Rot.from_matrix(Rk @ RS[tb].T).as_rotvec()).as_matrix()
                        R[t] = Dw @ RS[t]
                    else:  # ramp in (the clip's foot still turning): straight towards the flat pin
                        R[t] = RS[t] @ Rot.from_rotvec(w * Rot.from_matrix(RS[t].T @ Rk).as_rotvec()).as_matrix()
                    # sole centre: clip (root jitter removed) + the base frame's offset to the pin, scaled
                    P[t] = cS[t] + dr[t] + w * (ck - cS[tb] - dr[tb]) - R[t] @ G["cl"]
            low_of = lambda t: float(((P[t] + G["ends"][s] @ R[t].T)[:, 2] - G["rad"][s]).min())  # noqa: E731
            need = np.array([0.0 if app[t] else max(0.0, -low_of(t)) for t in range(T)])
            need[cf["st"]] = 0.0
            flat = app & (cf["wR"] >= 1.0)
            lift[s] = ffc.smooth_upper(need, cf["st"] | flat, a.lift_smooth)
            if rules:  # per-frame leg ranges: the ankle margin in stance and the flat approach, fading over the ramps
                mw = np.where(cf["kind"] == APPROACH, cf["wR"], np.where(cf["idx"] >= 0, cf["w"], 0.0))
                G.setdefault("rng_t", {})[s] = rng0[s][None] + mw[:, None, None] * mar[None]
                G.setdefault("kind_t", {})[s] = cf["kind"]
                G.setdefault("wR_t", {})[s] = cf["wR"]
            h, h_ideal = np.zeros(T), np.zeros(T)
            for ld in cf["lands"]:  # approach height: lowest sole point of the target (the lift is taken back out)
                aL, kc, m = ld["start"], ld["contact"], ld["flat"]
                fr = np.arange(aL, kc + 1)
                h_ref = np.maximum(cf["low"][fr] + dr[fr, 2], 0.0)
                hb = [low_of(t) + lift[s][t] if t >= 0 else h_ref[0] for t in (aL - 2, aL - 1)]
                # how low the leg can have the foot (pelvis as it is), with the landing knee and --reach-margin left on
                # the hip joints so that the path runs along the bound away from the joint stops: the flat frames
                # inside the stance ankle range, the frames before them (while the foot is under 25 cm) with the ankle
                # limits opened (their pose is still turning flat; no bound where none is found)
                # (where no height is found with the margin: without it, then with the plain knee guard; a frame
                # without any takes its neighbours' bound)
                hmin = np.zeros(len(fr))
                for t in fr[:-1]:
                    if t < kc - m and h_ref[t - aL] > 0.25:
                        continue
                    c = P[t] + R[t] @ G["cl"]
                    c[2] = -lowest_rel(R[t], s)
                    rng = G["rng_stance"][s] if t >= kc - m else G["rng_open"][s]
                    for rg, kn in ((rng + hipm, ld["knee_req"]), (rng, ld["knee_req"]), (rng, a.knee_ok)):
                        hmin[t - aL] = reach_height(s, t, c - R[t] @ G["cl"], R[t], rg, kn, np.nan)
                        if not np.isnan(hmin[t - aL]):
                            break
                okh = ~np.isnan(hmin)
                hmin = np.interp(np.arange(len(fr)), np.flatnonzero(okh), hmin[okh])
                hh, slack, aslack = landing_height(h_ref, hb, m, hmin, opts, dt)
                ld["vz_slack"], ld["reach_h"], ld["acc_slack"] = slack / dt, float(hmin[len(fr) - 1 - m:].max()), aslack / dt**2
                h[fr] = hh
                if a.approach_log:
                    print(f"    {s} approach to {kc} (frames {aL}-{kc}, flat from {kc - m}): descent-cap slack {slack / dt:.2f} m/s, "
                          f"acceleration slack {aslack / dt**2:.1f} m/s2\n      source mm " + " ".join(f"{v * 1e3:5.0f}" for v in h_ref)
                          + "\n      reach  mm " + " ".join(f"{v * 1e3:5.0f}" for v in hmin) + "\n      height mm "
                          + " ".join(f"{v * 1e3:5.0f}" for v in hh))
                h_ideal[fr] = landing_height(h_ref, hb, m, np.zeros(len(fr)), opts, dt)[0] if hmin.any() else hh
                for t in fr[:-1]:
                    c = P[t] + R[t] @ G["cl"]
                    c[2] = hh[t - aL] - lift[s][t] - lowest_rel(R[t], s)
                    P[t] = c - R[t] @ G["cl"]
            for s_ in SIDES:
                G["leg_rng"][s_] = rng0[s_]
            foot_T[s] = dict(p=P, R=R, stance=cf["st"], w=cf["w"], idx=cf["idx"])
            if rules:
                # (the placement search asks for the approach heights of the rule, not the ones the current reach allows)
                G["place"][s] = dict(st=cf["st"], w=cf["w"], cS=cS + dr, h=h_ideal, knee={ld["phase"]: ld["knee_req"] for ld in cf["lands"]})
                cf["flat"] = flat
            if verbose:
                print(f"  {s} lift outside stance: {int((need > 0).sum())} frames need it (max {need.max() * 1000:.1f} mm), "
                      f"lift max {lift[s].max() * 1000:.1f} mm over {int((lift[s] > 0).sum())} frames")
        G["foot_T"], G["lift"] = foot_T, lift

    def stance_tilts(q):
        return {s: np.array([tilt_total(foot_state(kin(q[t]), s)["R"]) if clipf[s]["st"][t] else 0.0 for t in range(T)])
                for s in SIDES}

    def refine_pins(q, label):
        """Phases whose flat sole is out of reach (joint limits) in some frame: the pin is turned (yaw) and / or moved
        along the foot's lateral axis by the smallest grid offset that makes the sole flat (<= --flat-tol) in every
        frame of the phase, else by the one with the least largest tilt. (--landing 0: as fix_feet_com.)"""
        G["qbase"] = q
        tl = stance_tilts(q)
        changed = False
        grid = [(np.radians(dy), dl * 1e-3) for dy in np.arange(-a.pin_yaw, a.pin_yaw + 0.1, 2)
                for dl in np.arange(-a.pin_lat, a.pin_lat + 0.1, 5)]
        for s in SIDES:
            for k, (p0, p1) in enumerate(G["phase_runs"][s]):
                worst = tl[s][p0:p1 + 1].max()
                if worst <= a.flat_tol:
                    continue
                cur = G["pin_off"][s][k]
                cands = [(cur[0] + dy, cur[1] + dl) for dy, dl in grid
                         if abs(cur[0] + dy) <= np.radians(a.pin_yaw) + 1e-9 and abs(cur[1] + dl) <= a.pin_lat * 1e-3 + 1e-9]
                vals = pmap(ffc.phase_eval, [(s, k, dy, dl) for dy, dl in cands])
                size = [abs(dy) / np.radians(4) + abs(dl) / 0.01 for dy, dl in cands]
                # flat everywhere with the knee kept off the guard (--knee-ok), smallest offset; else least tilt
                pen = [v[0] + 0.3 * max(0.0, a.knee_ok - v[2]) for v in vals]
                okc = [i for i, v in enumerate(vals) if v[0] <= a.flat_tol and v[2] >= a.knee_ok]
                i = min(okc, key=lambda j: size[j]) if okc else min(range(len(cands)), key=lambda j: (round(pen[j], 1), size[j]))
                i0 = cands.index(cur) if cur in cands else None
                # adopted when it lowers the largest tilt (and knee shortfall) and does not tilt the phase more on average
                take = cands[i] != cur and (i0 is None or (pen[i] < pen[i0] - 0.05 and vals[i][1] <= vals[i0][1] + 0.05))
                print(f"  {label}: {s} phase {p0}-{p1}: sole tilt up to {worst:.2f} deg (limit-bound); best pin turned "
                      f"{np.degrees(cands[i][0]):+.0f} deg, moved {cands[i][1] * 1000:+.0f} mm laterally -> tilt up to "
                      f"{vals[i][0]:.2f} deg (mean {vals[i][1]:.2f}), knee >= {vals[i][2]:.1f} deg"
                      + (f"; current pin {np.degrees(cur[0]):+.0f} deg / {cur[1] * 1000:+.0f} mm: {vals[i0][0]:.2f} deg "
                         f"(mean {vals[i0][1]:.2f}), knee >= {vals[i0][2]:.1f}" if i0 is not None else "")
                      + ("; adopted" if take else "; kept the current pin"))
                if take:
                    G["pin_off"][s][k] = cands[i]
                    changed = True
        return changed

    place_log = {s: {} for s in SIDES}
    placed = {s: [False] * len(G["phase_runs"][s]) for s in SIDES}
    frozen = {s: [False] * len(G["phase_runs"][s]) for s in SIDES}
    for s in SIDES:  # placements of an earlier pass (contact-delay restart) for the phases that did not change
        for k, (p0, p1) in enumerate(G["phase_runs"][s]):
            if _cache and (s, int(p0), int(p1)) in _cache:
                G["delta"][s][k], frozen[s][k] = _cache[(s, int(p0), int(p1))]
                placed[s][k] = True

    def place_phases(q, label):
        """Rule 3, placement: a phase (its stance frames and the flat approach frames before its touchdown) that is
        not reachable (place_eval: ankle margin; approach height; landing knee) at its current placement is moved /
        turned by the smallest change (size: --place-unit) that makes every frame reachable: candidates on a grid in
        order of size, the first reachable one refined towards the start. A phase that the foot enters on the floor
        within two ramps of the previous phase starts from that phase's offset, any other from the source's placement.
        Where no placement brings the flat approach within the leg's reach at the heights of the rule (the pelvis is
        too high before the touchdown): among the placements that are reachable otherwise, the one with the least
        (size of the change + --place-reach per cm the foot has to stay above those heights); the descent is then as
        slow as the reach allows, and the phase is not searched again. Without any reachable candidate inside --place-move / --place-turn: the placement of least
        excess (compass search), moved back towards the start while it stays within 1 deg of that; taken only if it
        is at least 0.5 deg better than staying. What is left (sole tilt, descent speed) is reported."""
        G["qbase"] = q
        changed = False
        u_xy, u_yaw = a.place_unit[0] * 1e-3, np.radians(a.place_unit[1])
        size = lambda d: float(np.hypot(np.hypot(d[0], d[1]) / u_xy, d[2] / u_yaw))  # noqa: E731
        inside = lambda d: np.hypot(d[0], d[1]) <= a.place_move * 1e-3 + 1e-9 and abs(d[2]) <= np.radians(a.place_turn) + 1e-9  # noqa: E731
        g_xy, g_yaw = a.place_step[0] * 1e-3, np.radians(a.place_step[1])
        nx, ny = int(round(a.place_move / a.place_step[0])), int(round(a.place_turn / a.place_step[1]))
        grid = np.array([(i * g_xy, j * g_xy, l * g_yaw) for i in range(-nx, nx + 1) for j in range(-nx, nx + 1)
                         for l in range(-ny, ny + 1) if np.hypot(i, j) * g_xy <= a.place_move * 1e-3 + 1e-9])
        grid = grid[np.argsort([size(d) for d in grid], kind="stable")]
        for s in SIDES:
            cf = clipf[s]
            land_k = {ld["phase"] for ld in cf["lands"]}
            for k, (p0, p1) in enumerate(G["phase_runs"][s]):
                frames = [t for t in range(T) if cf["idx"][t] == k and (cf["st"][t] or cf["flat"][t])]
                # a phase that the foot enters on the floor within two ramps of the previous phase starts from that
                # phase's offset (nothing is added to the slide in between); any other from the source's placement
                near = k > 0 and k not in land_k and p0 - G["phase_runs"][s][k - 1][1] - 1 <= 2 * a.ramp
                org = G["delta"][s][k - 1].copy() if near else np.zeros(3)
                cur = G["delta"][s][k].copy() if placed[s][k] else org
                placed[s][k] = True
                # tier 0: every frame reachable, the flat approach at the heights of the rule. Tier 1 (a phase whose
                # approach no placement makes reachable at those heights): ankle, landing knee and leg clearance only;
                # its descent is then as slow as the leg's reach allows. A tier-1 phase is not searched again.
                tier = 1 if frozen[s][k] else 0
                v0, vals, _ = place_eval((s, k, *cur, frames, None, tier == 0))
                if v0 <= 1e-6:
                    if np.any(np.abs(cur - G["delta"][s][k]) > 1e-12):
                        G["delta"][s][k] = cur
                        changed = True
                        print(f"  {label}: {s} phase {p0}-{p1}: reachable at the previous phase's placement "
                              f"({cur[0] * 1000:+.1f}, {cur[1] * 1000:+.1f}) mm / {np.degrees(cur[2]):+.2f} deg (kept: joined on the floor)")
                    continue
                cgrid = org + grid
                cgrid = cgrid[[inside(d) for d in cgrid]]
                found = None
                order = [frames[i] for i in np.argsort(-vals, kind="stable")]
                if tier == 0:
                    for c0 in range(0, len(cgrid), 6000):
                        chunk = cgrid[c0:c0 + 6000]
                        res = pmap(place_eval, [(s, k, *d, order, 1e-6, True) for d in chunk])
                        hit = [i for i, r in enumerate(res) if r[0] <= 1e-6]
                        if hit:
                            found = chunk[hit[0]].copy()
                            break
                    if found is not None:
                        for g1, g2 in ((g_xy / 2, g_yaw / 2), (g_xy / 4, g_yaw / 4)):  # refinement: smaller reachable neighbours
                            for _ in range(6):
                                cands = [found + np.array([i * g1, j * g1, l * g2]) for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)]
                                cands += [org + f * (found - org) for f in (0.5, 0.7, 0.8, 0.9, 0.95)]
                                cands = [d for d in cands if size(d - org) < size(found - org) - 1e-9 and inside(d)]
                                res = pmap(place_eval, [(s, k, *d, order, 1e-6, True) for d in cands]) if cands else []
                                hit = [d for d, r in zip(cands, res) if r[0] <= 1e-6]
                                if not hit:
                                    break
                                found = min(hit, key=lambda d: size(d - org))
                    else:
                        tier = 1
                if tier == 1 and found is None:
                    # least (size of the change + place_reach per cm that a flat approach frame has to stay above its
                    # height) among the placements that are reachable otherwise; candidates in order of size
                    bestJ, raise_cm = np.inf, 0.0
                    for c0 in range(0, len(cgrid), 6000):
                        chunk = cgrid[c0:c0 + 6000]
                        if size(chunk[0] - org) >= bestJ:
                            break
                        res = pmap(place_eval, [(s, k, *d, order, 1e-6, False) for d in chunk])
                        for d, r in zip(chunk, res):
                            J = size(d - org) + a.place_reach * 100.0 * r[2]
                            if r[0] <= 1e-6 and J < bestJ - 1e-9:
                                bestJ, found, raise_cm = J, d.copy(), 100.0 * r[2]
                bad = np.array(frames)[vals > 1e-6]
                msg = (f"  {label}: {s} phase {p0}-{p1}: {len(bad)} of {len(frames)} frames out of reach at "
                       f"({cur[0] * 1000:+.0f}, {cur[1] * 1000:+.0f}) mm / {np.degrees(cur[2]):+.1f} deg"
                       + (f" (frames {bad.min()}-{bad.max()}, " + (f"short by up to {v0:.1f} deg)" if v0 < 1000 else "another joint limit)")
                          if len(bad) else ""))
                if found is not None:
                    frozen[s][k] = tier == 1
                    print(msg + f"; nearest reachable placement ({found[0] * 1000:+.1f}, {found[1] * 1000:+.1f}) mm / "
                          f"{np.degrees(found[2]):+.2f} deg (moved {np.hypot(found[0], found[1]) * 1000:.1f} mm)"
                          + (f"; no placement brings the flat approach within the leg's reach at the heights of the rule: this "
                             f"one keeps the foot <= {raise_cm:.0f} cm above them (the descent is as slow as the reach allows)"
                             if tier == 1 else ""))
                    place_log[s][k] = dict(reachable=True, approach_reach=tier == 0)
                else:  # nothing reachable: descend on the excess (compass search), then back towards the start
                    frozen[s][k] = True
                    best, vbest = cur.copy(), v0
                    st_xy, st_yaw = 4 * g_xy, 4 * g_yaw
                    for _ in range(4):
                        for _ in range(8):
                            cands = [best + np.array([i * st_xy, j * st_xy, l * st_yaw]) for i in (-1, 0, 1) for j in (-1, 0, 1)
                                     for l in (-1, 0, 1) if (i, j, l) != (0, 0, 0)]
                            cands = [d for d in cands if inside(d)]
                            vv = [r[0] for r in pmap(place_eval, [(s, k, *d, order, vbest, False) for d in cands])]
                            i = int(np.argmin(vv))
                            if vv[i] >= vbest - 0.05:
                                break
                            best, vbest = cands[i].copy(), vv[i]
                        st_xy, st_yaw = st_xy / 2, st_yaw / 2
                    if vbest < v0 - 0.5:
                        back = [org + f * (best - org) for f in (0.2, 0.4, 0.6, 0.8)]
                        vb = [r[0] for r in pmap(place_eval, [(s, k, *d, order, vbest + 1.0, False) for d in back])]
                        found = next((d for d, v in zip(back, vb) if v <= vbest + 1.0), best).copy()
                        vf = place_eval((s, k, *found, frames, None, False))[0]
                        print(msg + f"; no reachable placement within {a.place_move:.0f} mm / {a.place_turn:.0f} deg; least excess "
                              f"{vbest:.1f} deg: placement ({found[0] * 1000:+.0f}, {found[1] * 1000:+.0f}) mm / {np.degrees(found[2]):+.1f} deg "
                              f"(excess {vf:.1f} deg) taken")
                    else:
                        print(msg + f"; no reachable placement within {a.place_move:.0f} mm / {a.place_turn:.0f} deg and none "
                              f"that is 0.5 deg better (least excess {vbest:.1f} deg): placement kept")
                        vf = v0
                    place_log[s][k] = dict(reachable=False, excess_deg=float(vf))
                    if found is None:
                        continue
                if np.any(np.abs(found - G["delta"][s][k]) > 1e-12):
                    G["delta"][s][k] = found
                    changed = True
        for s in SIDES:
            G["leg_rng"][s] = rng0[s]
        return changed

    def adjust_pins(q, label):
        return place_phases(q, label) if rules else refine_pins(q, label)

    G["qbase"] = q0c.copy()
    rebuild_targets(verbose=True)

    # ---- 2. legs on the foot targets with the clip's root; pins adjusted where the flat sole is out of reach ----
    if rules:
        if place_phases(q0c.copy(), "placement (clip root)"):
            rebuild_targets(verbose=True)
        G["qbase"] = q0c.copy()
        # a touchdown whose descent cap the leg's reach does not allow (the pelvis comes down too late), or only with
        # a corner in the descent (more than half of --land-acc over that bound): contact one frame later (up to
        # --land-delay after the source's first touch), and everything again from the phases
        slow = [(s, ld) for s in SIDES for ld in clipf[s]["lands"]
                if (ld.get("vz_slack", 0.0) > 0.02 or ld.get("acc_slack", 0.0) > 0.5 * a.land_acc) and ld["delay"] < a.land_delay]
        if slow:
            late = {s: {ld["src_contact"]: ld["delay"] for ld in clipf[s]["lands"]} for s in SIDES}
            for s, ld in slow:
                late[s][ld["src_contact"]] += 1
            print("[rules] descent cap / smooth descent out of the leg's reach at " + ", ".join(
                f"{s} {ld['src_contact']} (reach {ld['reach_h'] * 100:.1f} cm up, {ld['vz_slack']:.2f} m/s over the cap, "
                f"{ld['acc_slack']:.1f} m/s2 over the acceleration bound)" for s, ld in slow)
                + f": contact one frame later ({late}), again from the phases")
            ffc.solve_legs = _ffc_solve_legs_orig
            cache = {(s, int(p0), int(p1)): (G["delta"][s][k].copy(), frozen[s][k])
                     for s in SIDES for k, (p0, p1) in enumerate(G["phase_runs"][s])}
            return main(argv, late, cache)
    res = pmap(ffc.build_frame, range(T))
    q1 = np.array([r[0] for r in res])
    print("  legs on the fixed feet (clip root): limit-bound (soft) solves "
          + ", ".join(f"{s} {sum(r[1][s][1] for r in res)}" for s in SIDES))
    if not rules and refine_pins(q1, "pins (clip root)"):
        rebuild_targets()
        G["qbase"] = q0c.copy()
        res = pmap(ffc.build_frame, range(T))
        q1 = np.array([r[0] for r in res])

    # ---- 3. swing foot pushed away from the other leg where they come closer than --leg-clearance ----
    def swing_push():
        """Legs on the targets without any push, then the swing-foot push where needed; returns the legs."""
        G["push"] = {s: np.zeros((T, 3)) for s in SIDES}
        G["qbase"] = q0c.copy()
        qcur = np.array([r[0] for r in pmap(ffc.build_frame, range(T))])
        G["qbase"] = qcur
        dist1 = np.array([ffc.leg_dist(x) for x in qcur])
        dist0 = np.array([ffc.leg_dist(x) for x in q0])
        jobs = []
        for r0, r1 in runs(dist1 < a.leg_clearance):
            wl, wr = G["foot_T"]["left"]["w"][r0:r1 + 1].mean(), G["foot_T"]["right"]["w"][r0:r1 + 1].mean()
            mover = "left" if wl < wr else "right"
            other = "right" if mover == "left" else "left"
            if np.any(G["foot_T"][mover]["w"][r0:r1 + 1] >= 1.0):
                print(f"  WARNING: legs closer than {a.leg_clearance * 1000:.0f} mm in {r0}-{r1} with both feet in stance")
                continue
            yv = np.mean([G["foot_T"][other]["R"][t][:2, 1] for t in range(r0, r1 + 1)], 0)
            n = np.r_[yv / np.linalg.norm(yv), 0.0] * (1.0 if mover == "left" else -1.0)  # away from the other foot
            jobs += [(t, mover, n) for t in range(r0, r1 + 1)]
            print(f"  legs closer than {a.leg_clearance * 1000:.0f} mm in {r0}-{r1} (min {dist1[r0:r1 + 1].min() * 1000:.1f} mm, "
                  f"clip {dist0[r0:r1 + 1].min() * 1000:.1f} mm): {mover} (swing) foot pushed along ({n[0]:+.2f}, {n[1]:+.2f})")
        if not jobs:
            return qcur
        e = pmap(min_push_rules if rules else ffc.min_push, jobs)
        for s in SIDES:
            need, dirs = np.zeros(T), np.zeros((T, 3))
            for (t, mv, n), v in zip(jobs, e):
                if mv == s:
                    need[t] = (0.12 if rules else 0.04) if np.isnan(v) else max(v, 1e-4)
                    dirs[t] = n
            if not need.any():
                continue
            prof = ffc.smooth_upper(need, G["foot_T"][s]["w"] >= 1.0, a.push_smooth)
            for r0, r1 in runs(prof > 0):  # one direction per push episode
                k = [t for t in range(r0, r1 + 1) if need[t] > 0]
                nn = dirs[k].mean(0) if k else dirs[need > 0].mean(0)
                G["push"][s][r0:r1 + 1] = prof[r0:r1 + 1, None] * (nn / np.linalg.norm(nn))[None]
            print(f"  {s} swing-foot push: up to {prof.max() * 1000:.1f} mm over {int((prof > 0).sum())} frames")
        G["qbase"] = q0c.copy()
        return np.array([r[0] for r in pmap(ffc.build_frame, range(T))])

    q1 = swing_push()

    # ---- 4. arms (floor only, legs of step 2/3) so that the CoM step sees them (--arms) ----
    G["q0_arm"] = None

    def arm_stage(qlegs, label):
        if not a.arms:
            return qlegs.copy()
        G["qlegs"] = qlegs
        floor = {s: np.full(T, -1.0) for s in SIDES}
        hz = np.zeros((T, 2))
        for t in range(T):
            q = qlegs[t].copy()
            for s in SIDES:
                q[G["arm_cols"][s]] = q0[t, G["arm_cols"][s]]
            d = kin(q)
            hz[t] = [min(ffc.lowest_z(G["m"], d, g) for g in G["arm_geoms"][s]) for s in SIDES]
        for i, s in enumerate(SIDES):
            need = np.maximum(0.0, a.hand_aim - hz[:, i])
            lift_h = ffc.smooth_upper(need, np.zeros(T, bool), a.hand_smooth)
            floor[s] = np.where(lift_h > 0, hz[:, i] + lift_h, -1.0)
            print(f"  {label}: {s} arm lowest geom min {hz[:, i].min() * 100:.1f} cm, {int((need > 0).sum())} frames below "
                  f"{a.hand_aim * 100:.2f} cm; lift up to {lift_h.max() * 100:.1f} cm over {int((lift_h > 0).sum())} frames")
        G["arm_floor"] = floor
        arms = np.array(pmap(ffc.arm_frame, range(T)))
        cols = [c for s in SIDES for c in G["arm_cols"][s]]
        if a.arm_smooth > 0:  # Gaussian smoothing of the arm offsets from the clip (removes kinks where a hinge engages)
            half = int(np.ceil(4 * a.arm_smooth))
            ker = np.exp(-0.5 * (np.arange(-half, half + 1) / a.arm_smooth) ** 2)
            ker /= ker.sum()
            off = arms - q0[:, cols]
            off = np.stack([np.convolve(np.pad(off[:, j], half, mode="edge"), ker, mode="valid") for j in range(off.shape[1])], 1)
            rng = np.concatenate([G["arm_rng"][s] for s in SIDES])
            arms = np.clip(q0[:, cols] + off, rng[:, 0], rng[:, 1])
        q = qlegs.copy()
        q[:, cols] = arms
        # where the smoothing gave back clearance: smallest further change (from the smoothed angles)
        fix = [t for t in range(T) if ffc.arm_violation(q[t], a.hand_clearance + 0.0005, 0.0031, t) > 0]
        if fix:
            G["qlegs"] = q
            G["arm_floor"] = {s: np.full(T, a.hand_clearance + 0.001) for s in SIDES}
            keep = G["q0"]
            G["q0"] = q  # regularise towards the smoothed arms
            G["opts"]["self_ik"] = 0.0032
            arms2 = pmap(ffc.arm_frame, fix)
            G["q0"], G["opts"]["self_ik"] = keep, a.self_clearance
            for t, x in zip(fix, arms2):
                q[t, cols] = x
            print(f"  {label}: {len(fix)} frames re-projected after the smoothing")
        return q

    # ---- 5. root schedules. Common: the drop where a leg cannot reach its target with the knee >= knee_ok. Largebox
    #         (--com-shift): backward root shift in the stoops, first from the static CoM (per-frame bisection), then
    #         re-solved with the dynamics (SG21 inverse-dynamics ZMP, linearised schedule QP); torso-thigh lift
    #         (--trunk-min / --trunk-keep). Pins re-checked with the moved root ----
    stoop = np.ones(T, bool)
    stoop[a.keep_carry[0]:a.keep_carry[1] + 1] = False
    zone = np.zeros(T, bool)  # frames where the shift may be non-zero (the stoop-1 shift unwinds in the carry)
    zone[:a.shift_zone[0] + 1] = True
    zone[a.shift_zone[1]:] = True
    zst = np.zeros(T, bool)  # stoop frames of the ZMP margin
    zst[:a.zmp_stoops[0] + 1] = True
    zst[a.zmp_stoops[1]:] = True
    Aop = ffc.sg_acc_operator(T, dt)
    Z0 = ffc.zmp_traj(q0, dt)[0]
    zm0 = np.array([ffc.hull_margin(ffc.support_hull_pts(kin(q0[t])), Z0[t]) for t in range(T)])

    def z_loop(q2, upmin, dzmin):
        """Root lift where the torso comes closer to a thigh than trunk_req (moving the pelvis back flexes the hips),
        root drop where a leg cannot reach its foot target with the knee >= knee_ok (a stance foot held flat at the end
        of its phase while the clip already lifts the heel): smallest per-frame values, smooth envelopes."""
        res = None
        for _ in range(3):
            tl2 = np.array([ffc.trunk_dist(x) for x in q2])
            kn2 = np.array([min(ffc.knee_deg(x, s) for s in SIDES) for x in q2])
            t_up = [t for t in range(T) if tl2[t] < G["trunk_req"][t] - 1e-9]
            t_dz = [t for t in range(T) if kn2[t] < a.knee_ok - 1e-9]
            if not t_up and not t_dz:
                break
            if t_up:
                v = np.array(pmap(ffc.min_up, t_up))
                if np.isnan(v).any():
                    print(f"  WARNING: no root lift up to 4 cm clears the torso in frames {np.array(t_up)[np.isnan(v)]}")
                upmin[t_up] = np.maximum(upmin[t_up], np.nan_to_num(v, nan=0.04))
                G["up"] = ffc.envelope(upmin, np.ones(T, bool), a.shift_smooth, a.shift_ramp, a.z_acc * dt**2)
            if t_dz:
                v = np.array(pmap(ffc.min_drop, t_dz))
                if np.isnan(v).any():
                    print(f"  WARNING: no root drop up to 3 cm keeps the knee >= {a.knee_ok} deg in frames "
                          f"{np.array(t_dz)[np.isnan(v)]}")
                dzmin[t_dz] = np.maximum(dzmin[t_dz], np.nan_to_num(v, nan=0.0))
                G["dz"] = ffc.envelope(dzmin, np.ones(T, bool), a.shift_smooth, a.shift_ramp, a.z_acc * dt**2)
            print(f"    torso / thigh closer than required in {len(t_up)} frames, knee < {a.knee_ok:.0f} deg in "
                  f"{len(t_dz)} frames: root lift max {G['up'].max() * 1000:.1f} mm (non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["up"] > 0)) or "none")
                  + f"), drop max {G['dz'].max() * 1000:.1f} mm (non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["dz"] > 0)) or "none") + ")")
            res = pmap(ffc.build_frame, range(T))
            q2 = np.array([r[0] for r in res])
        if res is not None:
            print("    legs: soft (limit-bound) solves " + ", ".join(f"{s} {sum(r[1][s][1] for r in res)}" for s in SIDES)
                  + f"; worst hard residual {max(r[1][s][0] for r in res for s in SIDES):.1e}")
        return q2

    def static_state(q3):
        meas3 = pmap(ffc.measure_frame, list(q3))
        m3 = np.array([mm["margin"] for mm in meas3])
        tl3 = np.array([mm["self_trunk"] for mm in meas3])
        kn3 = np.array([min(mm[f"{s}_knee"] for s in SIDES) for mm in meas3])
        z_short = int((tl3 < G["trunk_req"] - 1e-9).sum() + (kn3 < a.knee_ok - 1e-9).sum())
        return meas3, m3, tl3, kn3, z_short

    def zmp_state(q3):
        """SG21 ZMP of the clip q3, its margin in the 1-cm support, the per-frame requirement and the support."""
        Zk, Vk, Ak = ffc.zmp_traj(q3, dt)
        sup = [ffc.support_info(x) for x in q3]
        zm = np.array([ffc.hull_margin(p, z) if e is not None else np.nan for (p, e, _), z in zip(sup, Zk)])
        ds = np.array([b for _, _, b in sup])
        base = np.minimum(a.zmp_margin, np.nan_to_num(zm0, nan=a.zmp_margin) - a.zmp_worse)
        if zmA is not None:  # outside the stoops: where the feet fix alone (no shift) is already below, the shift may
            base = np.minimum(base, np.nan_to_num(zmA, nan=np.inf) - 0.002)  # not make it worse by more than 2 mm
        zreq = np.where(zst & ds, a.zmp_margin, base)
        return Zk, Vk, Ak, sup, zm, ds, zreq

    zmA = None  # SG21 ZMP margin of the clip with the fixed feet and no shift (set per outer pass)
    zmA_st = None  # ... against the stance foot alone in the single-stance frames

    def single_stance():
        """Frames with one foot in a stance phase while the other is in swing (ramp weight < 0.5), and that stance
        foot: the 1-cm support there may include the swing foot hovering a few mm above the floor, which carries no
        load (and the stance ankle the whole moment)."""
        out = {}
        for i, s_ in enumerate(SIDES):
            o_ = SIDES[1 - i]
            m_ = G["foot_T"][s_]["stance"] & ~G["foot_T"][o_]["stance"] & (G["foot_T"][o_]["w"] < 0.5)
            for t in np.flatnonzero(m_):
                out[int(t)] = s_
        return out

    def stance_pts(q, s_):
        f = foot_state(kin(q), s_)
        return f["pts"][:, :2]
    zmp_log, zmp_hist = [], []
    slack = np.zeros(T)
    for outer in range(3):
        qA = arm_stage(q1, "arms (clip root)")
        measA = pmap(ffc.measure_frame, list(qA))
        both_down = np.array([all(mm[f"{s}_low"] < SUPPORT_Z for s in SIDES) for mm in measA])
        any_stance = G["foot_T"]["left"]["stance"] | G["foot_T"]["right"]["stance"]
        req = stoop & any_stance & both_down  # frames where the static CoM must be >= mreq inside the support
        if a.no_shift:
            req[:] = False
        dbl = G["foot_T"]["left"]["stance"] & G["foot_T"]["right"]["stance"]
        for r0, r1 in runs(dbl):  # a hold: both feet in stance for >= hold_min frames (not a step hand-over)
            if r1 - r0 + 1 < a.hold_min:
                dbl[r0:r1 + 1] = False
        mreq = np.where(dbl, a.com_margin, a.com_margin_step)  # per-frame static target (holds: com_margin)
        G["mreq"] = mreq
        margA = np.array([mm["margin"] for mm in measA])
        short = req & ~(margA >= mreq)
        if req.any():
            print(f"  CoM margin, feet and hands fixed (clip root), stoop frames with a stance foot and both feet down: "
                  f"{int(req.sum())} ({int((req & dbl).sum())} with both feet in stance: target {a.com_margin * 100:.1f} cm, "
                  f"else {a.com_margin_step * 100:.1f} cm), short: {int(short.sum())} (min {np.nanmin(margA[req]) * 100:.1f} cm)")
        u = np.zeros((T, 3))
        for r0, r1 in runs(zone):  # per stoop: mean inward normal of the support edge the CoM is beyond / closest to
            normals, wts = [], []
            for t in range(r0, r1 + 1):
                if short[t]:
                    h = ConvexHull(ffc.support_hull_pts(kin(qA[t])))
                    k = int(np.argmax(h.equations[:, :2] @ measA[t]["com"] + h.equations[:, 2]))
                    normals.append(-h.equations[k, :2])
                    wts.append(mreq[t] - margA[t])
            if not normals:
                continue
            n = np.average(np.array(normals), axis=0, weights=np.array(wts))
            n /= np.linalg.norm(n)
            u[r0:r1 + 1, :2] = n
            fx = np.mean([G["foot_T"][s]["R"][t][:2, 0] for s in SIDES for t in range(r0, r1 + 1) if G["foot_T"][s]["stance"][t]], 0)
            ang = np.degrees(np.arccos(np.clip(np.dot(n, -fx / np.linalg.norm(fx)), -1, 1)))
            print(f"  shift zone {r0}-{r1}: shift direction ({n[0]:+.3f}, {n[1]:+.3f}), {ang:.1f} deg from straight back")
        G["u"] = u
        G["qbase"] = qA
        if not a.no_shift and a.zmp_iters > 0:
            ZA = ffc.zmp_traj(qA, dt)[0]
            zmA = np.array([ffc.hull_margin(ffc.support_hull_pts(kin(qA[t])), ZA[t]) for t in range(T)])
            sst = single_stance()
            zmA_st = {t: ffc.hull_margin(stance_pts(qA[t], s_), ZA[t]) for t, s_ in sst.items()}
        smin, upmin, dzmin = np.zeros(T), np.zeros(T), np.zeros(T)
        movable = zone & np.any(u != 0, axis=1)
        z_prev = np.inf
        for it in range(6):
            todo = [t for t in range(T) if req[t] and np.any(u[t] != 0)]
            vals = pmap(ffc.min_shift, todo)
            new = np.zeros(T)
            new[todo] = vals
            bad = [t for t, v in zip(todo, vals) if np.isnan(v)]
            if bad:
                print(f"  WARNING: no shift up to {a.max_shift * 100:.0f} cm reaches the margin in frames {bad}")
                new[bad] = a.max_shift
            smin = np.maximum(smin, new)
            # (with the ZMP stage this is only its starting point: the stage's QP bounds the acceleration and leaves
            # the clip's first frame free, where the hold target already needs a shift)
            G["s"] = ffc.envelope(smin, stoop & movable, a.shift_smooth, a.shift_ramp,
                                  None if a.zmp_iters > 0 else a.shift_acc * dt**2)
            print(f"  pass {it}: backward root shift per-frame minimum max {smin.max() * 100:.2f} cm "
                  f"({int((smin > 0).sum())} frames > 0); schedule max {G['s'].max() * 100:.2f} cm, non-zero in "
                  + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["s"] > 0)) or "none"))
            q2 = z_loop(np.array([r[0] for r in pmap(ffc.build_frame, range(T))]), upmin, dzmin)
            q3 = arm_stage(q2, "    arms (shifted root)")
            meas3, m3, tl3, kn3, z_short = static_state(q3)
            low_m = req & ~(m3 >= mreq)
            print(f"    CoM margin min {np.nanmin(m3[req]) * 100 if req.any() else np.nan:.2f} cm, frames short "
                  f"{int(low_m.sum())}" + (f" ({', '.join(f'f{t} {m3[t] * 100:.2f}/{mreq[t] * 100:.0f}' for t in np.flatnonzero(low_m))})"
                                           if low_m.any() else "") + f"; torso / thigh min {tl3.min() * 1000:.2f} mm, knee min {kn3.min():.2f} deg, "
                  f"frames short {z_short}")
            if not low_m.any() and not z_short:
                break
            if rules and not low_m.any() and z_short >= z_prev:  # the root lift / drop cannot do more
                print(f"    {z_short} frames stay short of the knee guard / torso clearance")
                break
            z_prev = z_short
            G["qbase"] = q3  # the next pass bisects with these arms

        # dynamics: the static schedule's own accelerations (and the rises' / descents' dynamics) move the ZMP of a
        # perfect tracker by about (z_c / g) x the CoM acceleration; the schedule is re-solved with the ZMP linearised
        # around the current clip (Gauss-Newton passes; the legs, root lift / drop and arms rebuilt after each)
        if a.zmp_iters > 0 and movable.any():
            G["qbase"] = q3
            act = zone | (np.abs(Aop[:, zone]).sum(1) > 0)  # frames whose ZMP the schedule moves
            for zit in range(a.zmp_iters + 1):
                Zk, Vk, Ak, sup, zm, ds, zreq = zmp_state(q3)
                eqok = np.array([e is not None for _, e, _ in sup])
                rows = np.flatnonzero(act & eqok & ~np.isnan(zm))
                zm_st = {t: ffc.hull_margin(stance_pts(q3[t], s_), Zk[t]) for t, s_ in sst.items()}
                st_short = [t for t in sst if act[t] and zm_st[t] < min(a.zmp_margin, zmA_st[t] - 0.002) - 1e-4]
                zsh = np.union1d(rows[zm[rows] < zreq[rows] - 1e-4], st_short).astype(int)
                dsr = np.flatnonzero(zst & ds & eqok)
                low_m = req & ~(m3 >= mreq)
                zmp_log.append((outer, zit, int(len(zsh)), float(np.nanmin(zm[dsr])), float(G["s"].max())))
                print(f"  ZMP pass {zit}: SG21 ZMP short of its requirement in {len(zsh)} frames"
                      + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(np.isin(np.arange(T), zsh)))}; worst "
                         f"{(zreq[zsh] - zm[zsh]).max() * 100:.2f} cm)" if len(zsh) else "")
                      + f"; stoop double-support min {np.nanmin(zm[dsr]) * 100:.2f} cm; static CoM short in "
                      f"{int(low_m.sum())}; shift max {G['s'].max() * 100:.2f} cm")
                if (not len(zsh) and not low_m.any() and not z_short) or zit == a.zmp_iters:
                    break
                if low_m.any():  # the root lift / drop moved: per-frame static minimum raised where it fell short
                    todo = list(np.flatnonzero(low_m))
                    vals = pmap(ffc.min_shift, todo)
                    smin[todo] = np.maximum(smin[todo], np.nan_to_num(np.array(vals), nan=a.max_shift))
                G["Qk"], G["Vk"], G["Ak"] = q3, Vk, Ak
                jac = pmap(ffc.zmp_jac, list(rows))
                lin = [(t, sup[t][1][:, :2], sup[t][1][:, 2], Zk[t], P, Az) for t, (P, Az) in zip(rows, jac)]
                jd = dict(zip(rows, jac))
                for t, s_ in sst.items():  # single stance: the stance foot alone, no worse than without the shift
                    if t not in jd:
                        continue
                    h_ = ConvexHull(stance_pts(q3[t], s_))
                    lin.append((t, h_.equations[:, :2], h_.equations[:, 2], Zk[t], jd[t][0], jd[t][1],
                                min(a.zmp_margin, zmA_st[t] - 0.002) + a.zmp_tol))
                s_prev = G["s"].copy()
                G["s"], slack = ffc.zmp_schedule(G["s"], smin, movable, lin, zreq + a.zmp_tol, Aop, dt, G["opts"])
                zmp_hist.append(dict(outer=outer, it=zit, s_prev=s_prev, s=G["s"].copy(), smin=smin.copy(), zm=zm.copy(),
                                     zreq=zreq.copy(), slack=slack.copy()))
                print(f"    schedule QP: shift max {G['s'].max() * 100:.2f} cm, non-zero in "
                      + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(G["s"] > 0)) or "none")
                      + f"; acceleration max {np.abs(np.diff(G['s'], 2)).max() / dt**2:.2f} m/s2; linearised ZMP slack in "
                      f"{int((slack > 1e-5).sum())} frames"
                      + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(slack > 1e-5))}, max {slack.max() * 100:.2f} cm)"
                         if (slack > 1e-5).any() else ""))
                q2 = z_loop(np.array([r[0] for r in pmap(ffc.build_frame, range(T))]), upmin, dzmin)
                q3 = arm_stage(q2, "    arms (shifted root)")
                meas3, m3, tl3, kn3, z_short = static_state(q3)
                G["qbase"] = q3
        if outer == 2 or not adjust_pins(q2, "placement (moved root)" if rules else "pins (shifted root)"):
            break
        rebuild_targets()
        G["s"], G["u"], G["up"], G["dz"] = np.zeros(T), np.zeros((T, 3)), np.zeros(T), np.zeros(T)
        q1 = swing_push()

    zcheck = (not a.no_shift) and a.zmp_iters > 0
    act = zone | (np.abs(Aop[:, zone]).sum(1) > 0)  # frames whose ZMP the shift schedule moves

    # ---- 5b. branch settling (rule 3 on): every frame's legs were solved on their own, so a leg outside its pinned
    #          phases can sit on another branch than its neighbours for a frame (a limit-bound solve has several
    #          solutions; an exact one can be reached two ways where the clip's leg is on its stops). Forward / backward
    #          sweeps re-solve such a leg next to the mean of its two neighbours (settle_leg) ----
    if rules and a.settle_sweeps > 0:
        qs = q3.copy()
        moved = {s: np.zeros(T, bool) for s in SIDES}
        for sweep in range(a.settle_sweeps):
            biggest = 0.0
            for t in (range(1, T - 1) if sweep % 2 == 0 else range(T - 2, 0, -1)):
                tg = ffc.frame_targets(t)
                for s in SIDES:
                    x = settle_leg(qs[t], qs[t - 1], qs[t + 1], t, s, tg[s])
                    if x is None:
                        continue
                    ch = float(np.abs(x - qs[t, G["leg_cols"][s]]).max())
                    if ch > 1e-6:
                        moved[s][t] = True
                        biggest = max(biggest, ch)
                    qs[t, G["leg_cols"][s]] = x
            if biggest < np.radians(0.02):
                break
        for s in SIDES:
            G["leg_rng"][s] = rng0[s]
        dq_ = np.degrees(np.abs(qs - q3))
        print(f"  branch settling ({sweep + 1} sweeps, last change {np.degrees(biggest):.3f} deg): "
              + "; ".join(f"{s} {int(moved[s].sum())} frames re-solved next to their neighbours ("
                          + (", ".join(f"{r0}-{r1}" for r0, r1 in runs(moved[s])) or "none")
                          + f"), largest joint change {dq_[:, G['leg_cols'][s]].max():.1f} deg" for s in SIDES))
        q3 = qs
        meas3 = pmap(ffc.measure_frame, list(q3))

    # ---- 6. joint accelerations over the clip's own per-joint maximum: joint-space clean-up where the joint is free
    #         (leg joints outside their foot's stance phases and flat approaches, arm joints anywhere); kept only if
    #         the floor / clearance checks still hold ----
    if a.acc_clean:
        free = np.ones((T, len(names)), bool)
        for s in SIDES:
            for c in G["leg_cols"][s]:
                free[:, c - 7] = ~G["foot_T"][s]["stance"]
                if rules:
                    free[:, c - 7] &= ~clipf[s]["flat"]
        cols_all = [G["leg_cols"][s][i] for s in SIDES for i in range(6)] + [c for s in SIDES for c in G["arm_cols"][s]]
        jsel = [c - 7 for c in cols_all]
        jr_ = np.array([G["m"].jnt_range[G["m"].joint(n).id] for n in names])
        if rules:
            newj, wins = limit_joint_acc_rules(q3[:, 7:][:, jsel], q0[:, 7:][:, jsel], free[:, jsel], jr_[jsel, 0], jr_[jsel, 1], dt)
        else:
            newj, wins = ffc.limit_joint_acc(q3[:, 7:][:, jsel], q0[:, 7:][:, jsel], free[:, jsel], dt)
        meas0_ = pmap(ffc.measure_frame, list(q0))

        floor_tol = -5e-4 if rules else -5e-5  # (rules: the floor pass below takes a sub-mm dip back out)

        def bad_frames(mm_list, qq, why=None):
            """Frames that fail a check; why (dict): per check the frames that fail it."""
            get_ = lambda k: np.array([mm[k] for mm in mm_list])  # noqa: E731
            get0 = lambda k: np.array([mm[k] for mm in meas0_])  # noqa: E731
            parts = {}
            if rules:  # a smoothed joint must stay inside its range
                parts["joint limit"] = np.any((qq[:, 7:] < jr_[:, 0] - 1e-7) | (qq[:, 7:] > jr_[:, 1] + 1e-7), axis=1)
            parts["sole under the floor"] = np.minimum(get_("left_low"), get_("right_low")) < floor_tol
            parts["arm under the floor clearance"] = (get_("hand_z") < a.hand_clearance) if a.arms else np.zeros(T, bool)
            parts["arm clearance"] = (get_("self_arm") < 0.003) & (get_("self_arm") < get0("self_arm") - 1e-9)
            # (rules: the clearance that the swing-foot push established is not smoothed away again)
            parts["leg-leg clearance"] = ((get_("self_leg") < (a.leg_clearance - 5e-5 if rules else 0.003))
                                          & (get_("self_leg") < get0("self_leg") - 1e-9))
            parts["static CoM margin"] = req & ~(get_("margin") >= mreq)
            parts["waist load"] = get_("load") > get0("load") + (0.05 if rules else 1e-6)  # (rules: 0.05 Nm, reported)
            parts["torso-thigh clearance"] = get_("self_trunk") < G["trunk_req"] - 1e-9
            parts["knee guard"] = np.minimum(get_("left_knee"), get_("right_knee")) < a.knee_ok - 1e-9
            if zcheck:  # the dynamic ZMP where the shift acts
                zm_, zreq_ = zmp_state(qq)[4:7:2]
                parts["ZMP"] = act & ~np.isnan(zm_) & (zm_ < zreq_ - 1e-4)
            if why is not None:
                why.update(parts)
            return np.any(list(parts.values()), axis=0)
        bad3 = bad_frames(meas3, q3)  # frames already failing before the clean-up are not held against it
        why_drop = {}
        armc = {c for s_ in SIDES for c in G["arm_cols"][s_]}
        if rules:
            # the windows of a joint that overlap are one window; each is tried on its own on top of those kept so far
            # (legs first), so a window is not dropped for what another joint's window does
            merged = []
            for w in sorted(wins):
                if merged and merged[-1][0] == w[0] and w[1] <= merged[-1][2] + 2:
                    merged[-1] = (w[0], merged[-1][1], max(merged[-1][2], w[2]))
                else:
                    merged.append(tuple(w))
            wins = merged
            keep, qc, measC = [], q3.copy(), list(meas3)
            for w in sorted(wins, key=lambda w_: (cols_all[w_[0]] in armc, w_[1])):
                j, wa, wb = w
                fr = list(range(max(wa - 1, 0), min(wb + 2, T)))
                qt, mt = qc.copy(), list(measC)
                qt[wa:wb + 1, cols_all[j]] = newj[wa:wb + 1, j]
                for t in fr:
                    mt[t] = ffc.measure_frame(qt[t])
                why = {}
                badw = bad_frames(mt, qt, why) & ~bad3
                if badw[fr].any():
                    why_drop[w] = [k for k, v in why.items() if (v & ~bad3)[fr].any()]
                else:
                    keep.append(w)
                    qc, measC = qt, mt
            bad = bad_frames(measC, qc) & ~bad3
        else:
            keep = list(wins)
            for _ in range(4):  # windows whose frames would break a check are dropped (joint back to the clean-up input)
                qc = q3.copy()
                for j, wa, wb in keep:
                    qc[wa:wb + 1, cols_all[j]] = newj[wa:wb + 1, j]
                measC = pmap(ffc.measure_frame, list(qc))
                bad = bad_frames(measC, qc) & ~bad3
                drop = [w for w in keep if bad[max(w[1] - 1, 0):w[2] + 2].any()]
                if not drop:
                    break
                keep = [w for w in keep if w not in drop]
        # arm windows dropped above: the smoothing again with the forearm clearance, the arm floor and the waist load
        # linearised as constraints (re-linearised until the exact checks hold), kept if no check breaks
        bound_all = np.abs(np.diff(q0[:, 7:], 2, axis=0)).max(0) * (1 + 1e-9)
        load_max = np.array([mm["load"] for mm in meas0_]) + 1e-6
        rescued = []
        arm_extra = []  # (frames a..b, arm columns, values) of the redone windows
        for j, wa, wb in [w for w in wins if w not in keep and cols_all[w[0]] in armc]:
            qb = q3.copy()
            for jj, xa, xb in keep:
                qb[xa:xb + 1, cols_all[jj]] = newj[xa:xb + 1, jj]
            for xa, xb, cs_, xv in arm_extra:
                qb[xa:xb + 1, cs_] = xv
            side = next(s_ for s_ in SIDES if cols_all[j] in G["arm_cols"][s_])
            cs = G["arm_cols"][side]
            x = ffc.arm_window_qp(qb, cs, wa, wb, [bound_all[c - 7] for c in cs], (0.003, a.hand_clearance, load_max))
            if x is None:
                continue
            qb[wa:wb + 1, cs] = x
            measB = pmap(ffc.measure_frame, list(qb))
            if not (bad_frames(measB, qb) & ~bad3).any():
                arm_extra.append((wa, wb, cs, x))
                rescued.append((j, wa, wb))
        if rescued:
            qc = q3.copy()
            for j, wa, wb in keep:
                qc[wa:wb + 1, cols_all[j]] = newj[wa:wb + 1, j]
            for wa, wb, cs, xv in arm_extra:
                qc[wa:wb + 1, cs] = xv
            measC = pmap(ffc.measure_frame, list(qc))
            bad = bad_frames(measC, qc) & ~bad3
            print("  acceleration clean-up, arm windows redone (that arm's shoulder pitch / roll and elbow together, the "
                  "clearance / floor / load linearised): " + ", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" for j, wa, wb in rescued))
        print(f"  acceleration clean-up: kept {len(keep)} of {len(wins)} joint windows ("
              + ", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" for j, wa, wb in keep) + "); dropped (a check would fail): "
              + (", ".join(f"{names[cols_all[j] - 7]} {wa}-{wb}" + (f" [{' + '.join(why_drop.get((j, wa, wb), []))}]" if rules else "")
                           for j, wa, wb in wins if (j, wa, wb) not in keep and (j, wa, wb) not in rescued) or "none"))
        if (keep or rescued) and not bad.any():
            q3, meas3 = qc, measC

    if rules:  # floor pass: a foot outside its pinned phases that ends up under the floor (clean-up) is lifted back
        nfix, worst = 0, 0.0
        for t in range(T):
            for s in SIDES:
                if G["foot_T"][s]["stance"][t]:
                    continue
                f = foot_state(kin(q3[t]), s)
                dip = -f["bottom"].min()
                if dip > 1e-7:
                    G["leg_rng"][s] = rng0[s]
                    qq = q3[t].copy()
                    if ffc.leg_ik_exact(qq, s, f["p"] + np.array([0.0, 0.0, dip + 1e-6]), f["R"], iters=200) <= 1e-7:
                        q3[t] = qq
                        nfix, worst = nfix + 1, max(worst, dip)
        if nfix:
            print(f"  floor pass: {nfix} foot-frames lifted by up to {worst * 1000:.3f} mm")
        if a.arms:  # arm pass: frames where an arm is still closer than 3 mm to the body (or under the floor clearance)
            for _ in range(2):
                fix = [t for t in range(T) if ffc.arm_violation(q3[t], a.hand_clearance, 0.003) > 0]
                if not fix:
                    break
                G["qlegs"], keep = q3, G["q0"]
                G["arm_floor"] = {s: np.full(T, a.hand_clearance + 0.001) for s in SIDES}
                G["q0"] = q3  # smallest change from the current arms
                G["opts"]["self_ik"] = 0.0035
                arms2 = pmap(ffc.arm_frame, fix)
                G["q0"], G["opts"]["self_ik"] = keep, a.self_clearance
                cols = [c for s in SIDES for c in G["arm_cols"][s]]
                for t, x in zip(fix, arms2):
                    q3[t, cols] = x
                left = [t for t in fix if ffc.arm_violation(q3[t], a.hand_clearance, 0.003) > 0]
                print(f"  arm pass: {len(fix)} frames with an arm closer than 3 mm to the body re-solved ({fix[0]}..{fix[-1]}); still closer: {left}")

    # ---- 7. write the clip (converter conventions) ----
    mc = mujoco.MjModel.from_xml_path(str(repo / a.conv_mjcf))
    assert [mc.joint(i).name for i in range(1, mc.njnt)] == names
    q = q3.copy()
    same = np.abs(q - q0) < 1e-13
    q[same] = q0[same]  # exact copies where nothing changed
    qvel = src["joint_vel"] + (ffc.converter_qvel(q, dt) - ffc.converter_qvel(q0, dt))
    old = forward_kinematics(mc, q0, src["joint_vel"])
    new = forward_kinematics(mc, q, qvel)
    for k in ("body_pos_w", "body_quat_w"):
        assert np.abs(old[k] - src[k]).max() < 1e-9, f"{k}: the conversion model does not reproduce the clip"
    out = dict(src)
    out["joint_pos"], out["joint_vel"] = q, qvel
    for k in BODY_KEYS:
        out[k] = src[k] + (new[k] - old[k])
    changed = np.any(q != q0, axis=1)
    hit = np.zeros(T + 2, bool)
    hit[np.flatnonzero(changed) + 1] = True
    touched = hit[:-2] | hit[1:-1] | hit[2:]
    touched[0] |= touched[1]
    touched[-1] |= touched[-2]
    for k in ("joint_pos", "joint_vel", *BODY_KEYS):
        badf = np.flatnonzero(np.any((out[k] != src[k]).reshape(T, -1), axis=1) & ~touched)
        assert not len(badf), f"{k} changed outside the edit, frames {badf}"
    np.savez(a.out, **out)
    if a.schedule_out:
        np.savez(a.schedule_out, s=G["s"], s_min=smin, u=u, dz=G["dz"], dz_min=dzmin, up=G["up"], up_min=upmin,
                 trunk_req=G["trunk_req"], tau0=G["tau0"], req=req, root_shift=q[:, :3] - q0[:, :3],
                 **{f"lift_{s}": G["lift"][s] for s in SIDES}, **{f"push_{s}": G["push"][s] for s in SIDES},
                 **{f"stance_{s}": G["foot_T"][s]["stance"] for s in SIDES}, **{f"w_{s}": G["foot_T"][s]["w"] for s in SIDES},
                 **{f"pin_off_{s}": np.array(G["pin_off"][s]) for s in SIDES},
                 **{f"delta_{s}": G["delta"][s] for s in SIDES}, **{f"kind_{s}": clipf[s]["kind"] for s in SIDES},
                 **{f"target_p_{s}": G["foot_T"][s]["p"] for s in SIDES}, **{f"target_R_{s}": G["foot_T"][s]["R"] for s in SIDES},
                 **{f"wR_{s}": clipf[s]["wR"] for s in SIDES}, root0=G["root0"],
                 **({f"arm_floor_{s}": G["arm_floor"][s] for s in SIDES} if a.arms else {}), margin_feet_hands=margA,
                 q_feet=q1, q_feet_arms=qA,
                 zmp_slack=slack, zmp_clip_margin=zm0, zmp_noshift_margin=np.full(T, np.nan) if zmA is None else zmA,
                 zone=zone, zmp_stoop=zst, mreq=mreq,
                 zmp_hist_s=np.array([h["s"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_zm=np.array([h["zm"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_zreq=np.array([h["zreq"] for h in zmp_hist]).reshape(-1, T),
                 zmp_hist_slack=np.array([h["slack"] for h in zmp_hist]).reshape(-1, T))

    # ---- 8. summary and self-check ----
    get = lambda lst, k: np.array([x[k] for x in lst])  # noqa: E731
    meas0 = pmap(ffc.measure_frame, list(q0))
    meas3 = pmap(ffc.measure_frame, list(q))
    print(f"[feet] changed frames {int(changed.sum())} of {T}; bit-identical (incl. velocities) {int((~touched).sum())}")
    checks = {}
    report = dict(motion=str(a.motion), out=str(a.out), frames=T, fps=1.0 / dt, argv=list(sys.argv[1:] if argv is None else argv),
                  feet={})
    worst_low, worst_tilt, worst_drift, worst_yaw = 0.0, 0.0, 0.0, 0.0
    tilt_over = []
    lows = np.stack([get(meas3, f"{s}_low") for s in SIDES], 1)
    for s in SIDES:
        st = G["foot_T"][s]["stance"]
        if not st.any():
            continue
        low = get(meas3, f"{s}_low")
        tl = get(meas3, f"{s}_tilt")
        worst_low = max(worst_low, np.abs(low[st]).max())
        worst_tilt = max(worst_tilt, np.abs(tl[st]).max())
        tilt_over += [(s, t, tl[t]) for t in np.flatnonzero(st) if np.abs(tl[t]).max() > 1.0]
        cc = get(meas3, f"{s}_c")
        yy = get(meas3, f"{s}_yaw")
        for k, (p0, p1) in enumerate(G["phase_runs"][s]):
            sl = slice(p0, p1 + 1)
            pk, Rk = ffc.pin_pose(s, k, *G["pin_off"][s][k])
            cxy, yk = (pk + Rk @ G["cl"])[:2], np.arctan2(Rk[1, 0], Rk[0, 0])
            worst_drift = max(worst_drift, np.linalg.norm(cc[sl, :2] - cxy, axis=1).max())
            dy = (yy[sl] - yk + np.pi) % (2 * np.pi) - np.pi
            worst_yaw = max(worst_yaw, np.degrees(np.abs(dy)).max())
    checks["stance soles on the floor (lowest point |z| <= 1 mm)"] = worst_low <= 0.001
    checks["no sole below the floor (any frame, 0.05 mm numerical tolerance)"] = lows.min() >= -5e-5
    checks["stance feet pinned (xy <= 1 mm, yaw <= 0.1 deg)"] = worst_drift <= 0.001 and worst_yaw <= 0.1
    print(f"  stance feet: lowest point |z| max {worst_low * 1000:.4f} mm, sole tilt max {worst_tilt:.2f} deg "
          f"({len(tilt_over)} stance foot-frames over 1 deg), pin drift max {worst_drift * 1000:.4f} mm / {worst_yaw:.4f} deg;"
          f" deepest sole point anywhere {lows.min() * 1000:.4f} mm")
    if tilt_over:
        print("    stance frames with the sole tilted > 1 deg (pitch/roll, limit-bound): "
              + ", ".join(f"{s[0]}{t} ({p:+.1f}/{r:+.1f})" for s, t, (p, r) in tilt_over))
    if rules:
        rule3_summary(a, q, q0, clipf, meas0, meas3, rng0, place_log, checks, report, dt)
    m3 = get(meas3, "margin")
    if req.any():
        checks[f"static CoM >= {a.com_margin * 100:.0f} cm inside the support (stoop frames, both feet in stance; "
               f"{a.com_margin_step * 100:.0f} cm with one foot in stance and both down)"] = bool(np.all(m3[req] >= mreq[req] - 1e-9))
        for lab, msk in (("both feet in stance", req & dbl), ("one foot in stance", req & ~dbl)):
            if msk.any():
                print(f"  static CoM margin, stoop frames, {lab} ({int(msk.sum())}): min "
                      f"{np.nanmin(get(meas0, 'margin')[msk]) * 100:.1f} -> {np.nanmin(m3[msk]) * 100:.2f} cm")
    # dynamic ZMP of a perfect tracker (SG21 inverse dynamics) in the 1-cm support
    Zf, _, _, supf, zmf, dsf, zreqf = zmp_state(q)
    dsr = zst & dsf & ~np.isnan(zmf)
    both_ok = ~np.isnan(zmf) & ~np.isnan(zm0)
    worse = both_ok & (zmf < zm0 - a.zmp_worse)
    worse_out = both_ok & (zmf < np.minimum(a.zmp_margin, zm0 - a.zmp_worse) - 1e-4)
    if dsr.any():
        print(f"  SG21 ZMP in the 1-cm support, stoop double-support frames ({int(dsr.sum())}): min "
              f"{np.nanmin(zm0[dsr]) * 100:.2f} -> {np.nanmin(zmf[dsr]) * 100:.2f} cm, below {a.zmp_margin * 100:.1f} cm in "
              f"{int((zm0[dsr] < a.zmp_margin).sum())} -> {int((zmf[dsr] < a.zmp_margin - 1e-4).sum())} frames"
              + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(dsr & (zmf < a.zmp_margin - 1e-4)))})"
                 if (dsr & (zmf < a.zmp_margin - 1e-4)).any() else ""))
    if a.com_shift or not rules:
        print(f"  SG21 ZMP vs the clip: more than {a.zmp_worse * 1000:.0f} mm worse in {int(worse.sum())} frames, of them below "
              f"min({a.zmp_margin * 100:.1f} cm, clip - {a.zmp_worse * 1000:.0f} mm) in {int(worse_out.sum())}"
              + (f" ({', '.join(f'{r0}-{r1}' for r0, r1 in runs(worse_out))})" if worse_out.any() else ""))
    if zcheck:
        by_shift = worse_out & act & ~dsr & ~np.isnan(zmA) & (zmf < zmA - 0.002 - 1e-4)
        by_feet = worse_out & ~by_shift & ~dsr
        if by_feet.any():
            print(f"    of them outside the stoop double-support frames with the fixed feet alone (no shift) already that "
                  f"low: {', '.join(f'{r0}-{r1}' for r0, r1 in runs(by_feet))} (no-shift clip "
                  + ", ".join(f"f{t} {zmA[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm; this clip "
                  + ", ".join(f"f{t} {zmf[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm; clip "
                  + ", ".join(f"f{t} {zm0[t] * 100:.1f}" for t in np.flatnonzero(by_feet)) + " cm)")
        sstf = single_stance()
        st_bad = [t for t, s_ in sstf.items() if act[t] and ffc.hull_margin(stance_pts(q[t], s_), Zf[t])
                  < min(a.zmp_margin, zmA_st[t] - 0.002) - 1e-4]
        print(f"  SG21 ZMP vs the stance foot alone in the {len(sstf)} single-stance frames (the other foot in swing): "
              f"pushed out by the shift (below min({a.zmp_margin * 100:.1f} cm, no-shift clip - 2 mm)) in {len(st_bad)}"
              + (f" ({', '.join(f'f{t}' for t in st_bad)})" if st_bad else ""))
        checks["SG21 ZMP in single stance: the shift pushes it no further out of the stance foot (2 mm)"] = not st_bad
        checks[f"SG21 ZMP >= {a.zmp_margin * 100:.1f} cm inside the 1-cm support (stoop double-support frames)"] = bool(
            np.all(zmf[dsr] >= a.zmp_margin - 1e-4))
        checks[f"SG21 ZMP elsewhere no worse than min({a.zmp_margin * 100:.1f} cm, clip - {a.zmp_worse * 1000:.0f} mm), or "
               f"than the fixed feet without the shift - 2 mm"] = bool(not by_shift.any())
    hz = get(meas3, "hand_z")
    if a.arms:
        checks[f"arm geoms >= {a.hand_clearance * 100:.1f} cm above the floor"] = hz.min() >= a.hand_clearance
    sa, sl_, st_ = get(meas3, "self_arm"), get(meas3, "self_leg"), get(meas3, "self_trunk")
    sa0, sl0, st0 = get(meas0, "self_arm"), get(meas0, "self_leg"), get(meas0, "self_trunk")
    leg_thr = a.leg_clearance - 1e-4 if rules else 0.003  # (rules: the swing-foot push target, 0.1 mm tolerance)
    checks[f"forearm >= 3 mm, leg-leg >= {leg_thr * 1000:.0f} mm (or >= the clip's), torso-thigh (training capsules) >= "
           f"{a.trunk_min * 1000:.0f} mm and >= min({a.trunk_keep * 1000:.0f} mm, clip's)"] = bool(
        np.all((sa >= 0.003) | (sa >= sa0 - 1e-9)) and np.all((sl_ >= leg_thr) | (sl_ >= sl0 - 1e-9))
        and np.all(st_ >= G["trunk_req"] - 1e-9))
    print(f"  lowest arm geom min {get(meas0, 'hand_z').min() * 100:.1f} -> {hz.min() * 100:.2f} cm; min distance forearm "
          f"{sa0.min() * 1000:.1f} -> {sa.min() * 1000:.1f} mm, leg-leg {sl0.min() * 1000:.1f} -> {sl_.min() * 1000:.1f} mm, "
          f"torso-thigh (training capsules) {st0.min() * 1000:.2f} (f{int(np.argmin(st0))}, {int((st0 < 0).sum())} frames < 0) -> "
          f"{st_.min() * 1000:.2f} mm (f{int(np.argmin(st_))}, {int((st_ < 0).sum())} frames < 0)")
    ld, ld0 = get(meas3, "load"), get(meas0, "load")
    wl_ok = bool(np.all(ld <= ld0 + (1e-3 if rules else 1e-6)))
    if rules:
        notes_early = {f"static waist-pitch load <= the clip's in every frame (1 mNm; largest increase {max(0.0, (ld - ld0).max()):.3f} Nm)": wl_ok}
    else:
        checks["static waist-pitch load <= the clip's in every frame"] = wl_ok
    print(f"  static waist-pitch load vs the clip per frame: higher in {int((ld > ld0 + 1e-6).sum())} frames (max "
          f"{(ld - ld0).max():+.4f} Nm), lower in {int((ld < ld0 - 1e-6).sum())} (by up to {(ld0 - ld).max():.2f} Nm); max "
          f"{ld0.max():.2f} -> {ld.max():.2f} Nm")
    kn = np.stack([get(meas3, f"{s}_knee") for s in SIDES], 1)
    kn0 = np.stack([get(meas0, f"{s}_knee") for s in SIDES], 1)
    checks[f"knee >= {a.knee_ok:.0f} deg (clip min {kn0.min():.1f})"] = bool(kn.min() >= a.knee_ok - 1e-9)
    print(f"  knee min left / right {kn0[:, 0].min():.2f} / {kn0[:, 1].min():.2f} -> {kn[:, 0].min():.2f} / "
          f"{kn[:, 1].min():.2f} deg; root lift max {G['up'].max() * 1000:.1f} mm, drop max {G['dz'].max() * 1000:.1f} mm")
    for s in SIDES:  # heel-offs: the heel rises monotonically over each ramp out where the clip's does
        heel, heel0 = get(meas3, f"{s}_heel"), get(meas0, f"{s}_heel")
        for k, (p0, p1) in enumerate(G["phase_runs"][s]):
            fr = [t for t in range(p1 + 1, T) if G["foot_T"][s]["idx"][t] == k]
            if len(fr) < 2:
                continue
            dh = np.diff(heel[fr])
            print(f"    {s} heel-off after {p0}-{p1} (f{fr[0]}-{fr[-1]}): heel {heel[fr[0]] * 1000:.1f} -> {heel[fr[-1]] * 1000:.1f}"
                  f" mm, largest drop between frames {max(0.0, -dh.min()) * 1000:.2f} mm (clip "
                  f"{max(0.0, -np.diff(heel0[fr]).min()) * 1000:.2f} mm)")
    m = G["m"]
    jr = np.array([m.jnt_range[m.joint(n).id] for n in names])
    hard = ((q[:, 7:] < jr[:, 0] - 1e-6) | (q[:, 7:] > jr[:, 1] + 1e-6)) & (np.abs(q[:, 7:] - q0[:, 7:]) > 0)
    vlim = {}
    for j in ET.parse(repo / a.urdf).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity"):
            vlim[j.get("name")] = float(lim.get("velocity"))
    vl = np.array([vlim[n] for n in names])
    share = (np.abs(np.diff(q[:, 7:], axis=0)) / dt / vl).max(0)
    share0 = (np.abs(np.diff(q0[:, 7:], axis=0)) / dt / vl).max(0)
    notes = dict(notes_early) if rules else {}  # rules mode: quality measures that are reported, not rules
    if rules:
        kinks = new_kinks(q[:, 7:], q0[:, 7:])
        checks["no new one-frame glitch (> 3 deg off its neighbours' mean) or reversal (> 4 deg / frame both sides) in any joint"] = not kinks
        if kinks:
            print("  new one-frame kinks: " + "; ".join(
                f"{kind} f{t} {names[j]} " + " ".join(f"{v:.1f}" for v in np.degrees(q[t - 2:t + 3, 7 + j])) for kind, t, j in kinks))
    if rules:
        checks["every joint inside its limits (1e-6 rad)"] = bool(not np.any((q[:, 7:] < jr[:, 0] - 1e-6) | (q[:, 7:] > jr[:, 1] + 1e-6)))
        # (1 %: a joint that the clip itself drives over its limit is re-solved under a pelvis that the jitter caps moved)
        checks["joint speeds <= the URDF limits (or within 1 % of the clip's own peak)"] = bool(
            np.all((share <= 1.0 + 1e-9) | (share <= 1.01 * share0)))
        notes["joint speeds <= 0.9 x URDF (or <= the clip's)"] = bool(np.all((share <= 0.9 + 1e-9) | (share <= share0 + 1e-9)))
    else:
        checks["joint limits, speed <= 0.9 x URDF (or <= the clip's)"] = bool(
            not hard.any() and np.all((share <= 0.9 + 1e-9) | (share <= share0 + 1e-9)))
    acc = np.abs(np.diff(q[:, 7:], 2, axis=0)).max(0) / dt**2
    acc0 = np.abs(np.diff(q0[:, 7:], 2, axis=0)).max(0) / dt**2
    racc = np.abs(np.diff(q[:, :3], 2, axis=0)).max(0) / dt**2
    racc0 = np.abs(np.diff(q0[:, :3], 2, axis=0)).max(0) / dt**2
    over = np.flatnonzero(acc > acc0 + 1e-9)
    legs_ = [c - 7 for s in SIDES for c in G["leg_cols"][s]]
    arms_ = [c - 7 for s in SIDES for c in G["arm_cols"][s]]
    (notes if rules else checks)["joint accelerations <= the clip's own maximum for that joint, root acceleration <= the clip's"] = bool(
        len(over) == 0 and np.all(racc <= racc0 + 1e-9))
    acc_t = np.abs(np.diff(q[:, 7:], 2, axis=0)) / dt**2
    print(f"  joint speed share max {share.max():.2f} (clip {share0.max():.2f}); largest leg / arm joint acceleration "
          f"{acc[legs_].max():.0f} / {acc[arms_].max():.0f} rad/s2 (clip {acc0[legs_].max():.0f} / {acc0[arms_].max():.0f}); "
          f"root acc xyz max {np.round(racc, 1)} (clip {np.round(racc0, 1)}) m/s2")
    print("  joints whose frame-to-frame acceleration exceeds the clip's own max for that joint: "
          + (", ".join(f"{names[j]} {acc[j]:.0f}/{acc0[j]:.0f} (+{100 * (acc[j] / acc0[j] - 1):.0f} %, frames "
                       f"{', '.join(str(int(t) + 1) for t in np.flatnonzero(acc_t[:, j] > acc0[j] + 1e-9))})" for j in over)
             or "none"))
    dq = np.degrees(np.abs(q[:, 7:] - q0[:, 7:]))
    print("  largest joint changes (deg): " + ", ".join(f"{names[j]} {dq[:, j].max():.1f}" for j in np.argsort(-dq.max(0))[:10]))
    sh = q[:, :3] - q0[:, :3]
    print(f"  root shift max {np.linalg.norm(sh, axis=1).max() * 100:.2f} cm (down {max(0, -sh[:, 2].min()) * 100:.2f}); "
          f"static waist load max {get(meas0, 'load').max():.2f} -> {get(meas3, 'load').max():.2f} Nm; trunk lean max "
          f"{get(meas0, 'lean').max():.2f} -> {get(meas3, 'lean').max():.2f} deg; torso world orientation change max "
          f"{max(np.degrees(Rot.from_matrix(kin(q0[t]).xmat[m.body('torso_link').id].reshape(3, 3).T @ kin(q[t]).xmat[m.body('torso_link').id].reshape(3, 3)).magnitude()) for t in range(T)):.2e} deg")
    print("  self-check: " + "; ".join(f"{k} {'OK' if v else 'FAIL'}" for k, v in checks.items()))
    if notes:
        print("  reported, not rules: " + "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in notes.items()))
    print(f"[feet] wrote {a.out} ({time.time() - t_start:.0f} s)")
    if a.report:
        report["checks"] = {k: bool(v) for k, v in checks.items()}
        report["notes"] = {k: bool(v) for k, v in notes.items()}
        report["joint_speed_share_max"] = {names[j]: [float(share0[j]), float(share[j])] for j in range(len(names)) if share[j] > share0[j] + 1e-9}
        report["joint_acc_over_clip_max"] = {names[j]: [float(acc0[j]), float(acc[j])] for j in over}
        report["root_acc_max_xyz"] = [[float(v) for v in racc0], [float(v) for v in racc]]
        report["root_shift_max_mm"] = float(np.linalg.norm(sh, axis=1).max() * 1000)
        report["root_drop_max_mm"] = float(G["dz"].max() * 1000)
        report["joint_change_max_deg"] = {names[j]: float(dq[:, j].max()) for j in range(len(names)) if dq[:, j].max() > 0}
        Path(a.report).write_text(json.dumps(report, indent=1))
    return 0 if all(checks.values()) else 2


def rule3_summary(a, q, q0, clipf, meas0, meas3, rng0, place_log, checks, report, dt):
    """Rule 3 numbers from the written clip: per touchdown, per phase, ankle margins, and what is left on the floor
    outside the pinned phases."""
    T = len(q)
    get = lambda lst, k: np.array([x[k] for x in lst])  # noqa: E731
    ia = [LEG.index("ankle_pitch"), LEG.index("ankle_roll")]
    mar_ok, flat_ok, vz_ok, vh_worst, relaxed = True, True, True, 0.0, []
    for s in SIDES:
        cf = clipf[s]
        low, low0 = get(meas3, f"{s}_low"), get(meas0, f"{s}_low")
        c, c0 = get(meas3, f"{s}_c"), get(meas0, f"{s}_c")
        yaw, yaw0 = np.unwrap(get(meas3, f"{s}_yaw")), np.unwrap(get(meas0, f"{s}_yaw"))
        tl = np.array([tilt_total(foot_state(kin(q[t]), s)["R"]) for t in range(T)])
        tl0 = np.array([tilt_total(foot_state(kin(q0[t]), s)["R"]) for t in range(T)])
        ank = np.degrees(q[:, [G["leg_cols"][s][i] for i in ia]])
        lim = np.degrees(rng0[s][ia])  # (2, 2): pitch lo/hi, roll lo/hi
        inside = np.minimum(ank - lim[:, 0], lim[:, 1] - ank).min(1)  # distance to the nearer limit, worse of pitch / roll
        vxy = np.r_[0.0, np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1) / dt]
        vxy0 = np.r_[0.0, np.linalg.norm(np.diff(c0[:, :2], axis=0), axis=1) / dt]
        dz, dz0 = np.r_[0.0, np.diff(low) / dt], np.r_[0.0, np.diff(low0) / dt]
        feet = dict(phases=[], touchdowns=[], floor_motion=[])
        pinned = cf["st"]
        if pinned.any():
            mar_ok &= bool(inside[pinned].min() >= a.ankle_margin - 1e-6)
        print(f"  {s}: ankle pitch / roll inside their limits by >= {inside[pinned].min() if pinned.any() else np.nan:.2f} deg in the "
              f"{int(pinned.sum())} pinned frames (clip: {np.minimum(np.degrees(q0[:, [G['leg_cols'][s][i] for i in ia]]) - lim[:, 0], lim[:, 1] - np.degrees(q0[:, [G['leg_cols'][s][i] for i in ia]])).min(1)[pinned].min() if pinned.any() else np.nan:.2f})")
        for k, (p0, p1) in enumerate(cf["ph"]):
            d = G["delta"][s][k]
            sl = slice(p0, p1 + 1)
            feet["phases"].append(dict(start=int(p0), end=int(p1), landing=bool(any(ld["contact"] == p0 for ld in cf["lands"])),
                                       moved_mm=float(np.hypot(d[0], d[1]) * 1000), dx_mm=float(d[0] * 1000), dy_mm=float(d[1] * 1000),
                                       turned_deg=float(np.degrees(d[2])), reachable=place_log[s].get(k, {}).get("reachable", True),
                                       tilt_max_deg=float(tl[sl].max()), ankle_inside_min_deg=float(inside[sl].min()),
                                       src_tilt_max_deg=float(tl0[sl].max()), src_low_min_mm=float(low0[sl].min() * 1000)))
            if np.any(d != 0):
                print(f"    phase {p0}-{p1}: placement moved {np.hypot(d[0], d[1]) * 1000:.1f} mm ({d[0] * 1000:+.1f}, {d[1] * 1000:+.1f}), "
                      f"turned {np.degrees(d[2]):+.2f} deg; sole tilt max {tl[sl].max():.2f} deg, ankle inside by >= {inside[sl].min():.2f} deg")
        for ld in cf["lands"]:
            kc, ks, m, aL = ld["contact"], ld["src_contact"], ld["flat"], ld["start"]
            band = [t for t in range(max(aL, 1), kc + 1) if low[t - 1] < a.land_height]  # steps that start below 5 cm
            band0 = [t for t in range(ld["apex"] + 1, ks + 1) if low0[t - 1] < a.land_height]
            vz = max((-dz[t] for t in band), default=0.0)
            vz0 = max((-dz0[t] for t in band0), default=0.0)
            fl = max(tl[kc - m:kc + 1])
            k = ld["phase"]
            d = G["delta"][s][k]
            move = np.linalg.norm(c[kc, :2] - c0[ks, :2])
            turn = np.degrees(yaw[kc] - yaw0[ks])
            ap0, ap1 = low0[ld["liftoff"]:ks + 1].max(), low[ld["liftoff"]:kc + 1].max()
            flat_ok &= bool(tl[kc] <= 3.0 and fl <= 3.0)
            vz_ok &= bool(vz <= a.land_vz + 1e-6)
            vh_worst = max(vh_worst, vxy[kc])
            if ld.get("vz_slack", 0.0) > 1e-6:
                relaxed.append(f"{s} {ks} (the leg reaches the floor only {ld['reach_h'] * 100:.1f} cm up in the flat approach)")
            ai = np.degrees(q[kc, [G["leg_cols"][s][i] for i in ia]])
            ai0 = np.degrees(q0[ks, [G["leg_cols"][s][i] for i in ia]])
            feet["touchdowns"].append(dict(
                contact=int(kc), src_contact=int(ks), apex_frame=int(ld["apex"]), apex_cm=[float(ap0 * 100), float(ap1 * 100)],
                tilt_deg=[float(tl0[ks]), float(tl[kc])], tilt_flat_window_max_deg=float(fl),
                ankle_pitch_roll_deg=[[float(v) for v in ai0], [float(v) for v in ai]],
                vz_last5cm_max=[float(vz0), float(vz)], vxy_at_contact=[float(vxy0[ks]), float(vxy[kc])],
                moved_from_src_contact_mm=float(move * 1000), turned_from_src_contact_deg=float(turn),
                placement_moved_mm=float(np.hypot(d[0], d[1]) * 1000), placement_turned_deg=float(np.degrees(d[2])),
                phase=[int(kc), int(ld["end"])], created=bool(ld["created"]), approach_start=int(aL), flat_frames=int(m),
                delay_frames=int(ld["delay"]), knee_deg=[float(np.degrees(q0[ks, G["leg_cols"][s][LEG.index("knee")]])),
                                                        float(np.degrees(q[kc, G["leg_cols"][s][LEG.index("knee")]]))],
                reach_height_cm=float(ld.get("reach_h", 0.0) * 100), vz_cap_slack=float(ld.get("vz_slack", 0.0)),
                acc_bound_slack=float(ld.get("acc_slack", 0.0))))
            print(f"    touchdown {ks}" + (f" (contact at {kc}, {ld['delay']} frames later)" if ld["delay"] else "")
                  + f": sole tilt at contact {tl0[ks]:.1f} -> {tl[kc]:.2f} deg (max {fl:.2f} over the last {m} "
                  f"frames); ankle pitch / roll {ai0[0]:+.1f} / {ai0[1]:+.1f} -> {ai[0]:+.1f} / {ai[1]:+.1f} deg; descent in the "
                  f"last 5 cm max {vz0:.2f} -> {vz:.2f} m/s; horizontal speed at contact {vxy0[ks]:.2f} -> {vxy[kc]:.3f} m/s; "
                  f"foot at contact {move * 1000:.0f} mm / {turn:+.1f} deg from the source's (of that the reach change "
                  f"{np.hypot(d[0], d[1]) * 1000:.0f} mm / {np.degrees(d[2]):+.1f} deg); swing apex {ap0 * 100:.1f} -> {ap1 * 100:.1f} cm")
        # what is left on the floor outside the pinned phases: slides, pivots, toe bounces (kept from the source)
        on = (low < a.contact) & ~pinned
        for r0, r1 in runs(on):
            if r1 - r0 < 2:
                continue
            sl = slice(r0, r1 + 1)
            path = float(np.linalg.norm(np.diff(c[sl, :2], axis=0), axis=1).sum())
            feet["floor_motion"].append(dict(start=int(r0), end=int(r1), slide_path_mm=path * 1000, yaw_range_deg=float(np.degrees(np.ptp(yaw[sl]))),
                                             tilt_max_deg=float(tl[sl].max()), tilt_mean_deg=float(tl[sl].mean()),
                                             src_slide_path_mm=float(np.linalg.norm(np.diff(c0[sl, :2], axis=0), axis=1).sum() * 1000),
                                             src_yaw_range_deg=float(np.degrees(np.ptp(yaw0[sl]))), src_tilt_max_deg=float(tl0[sl].max()),
                                             low_min_mm=float(low[sl].min() * 1000), src_low_min_mm=float(low0[sl].min() * 1000)))
        fm = feet["floor_motion"]
        print(f"  {s}: on the floor outside the pinned phases (kept from the source): {int(on.sum())} frames in {len(fm)} runs; "
              f"slide path {sum(x['slide_path_mm'] for x in fm):.0f} mm (source {sum(x['src_slide_path_mm'] for x in fm):.0f}), "
              f"heading change up to {max((x['yaw_range_deg'] for x in fm), default=0):.0f} deg in a run, sole tilt up to "
              f"{max((x['tilt_max_deg'] for x in fm), default=0):.1f} deg")
        for x in fm:
            print(f"      {x['start']:3d}-{x['end']:3d}: slide {x['slide_path_mm']:4.0f} mm, heading {x['yaw_range_deg']:5.1f} deg, tilt mean / max "
                  f"{x['tilt_mean_deg']:4.1f} / {x['tilt_max_deg']:4.1f} deg, lowest point {x['low_min_mm']:.1f} mm (source {x['src_low_min_mm']:.1f})")
        report["feet"][s] = feet
    checks[f"rule 3: sole flat (<= 3 deg) at every touchdown and over its flat approach"] = flat_ok
    checks[f"rule 3: descent <= {a.land_vz} m/s in the last {a.land_height * 100:.0f} cm of every touchdown"] = vz_ok
    checks[f"rule 3: ankle pitch / roll >= {a.ankle_margin} deg inside their limits in every pinned frame"] = mar_ok
    checks["rule 3: horizontal speed at contact <= 0.05 m/s"] = vh_worst <= 0.05
    if relaxed:
        print("  descent cap not met, the pelvis is too high for the leg: " + ", ".join(relaxed))


if __name__ == "__main__":
    raise SystemExit(main())
