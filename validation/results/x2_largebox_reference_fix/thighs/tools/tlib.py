"""Shared helpers for the X2 largebox hands-on-thighs reference (track 1).

Training MJCF (contacts off) for masses, collision capsules and the static / inverse-dynamics torques; the trunk
back-rotation reuses the closed form of build_largebox_reference.trunk (pelvis pitches about its own hip axis, so
the legs below the hip-pitch joints and the root position stay put)."""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog, least_squares

REPO = Path("/home/cai/holosoma")
FIX = REPO / "validation/results/x2_largebox_reference_fix"
sys.path.insert(0, str(FIX))
import build_largebox_reference as BL  # noqa: E402
import check_largebox_reference as E  # noqa: E402

TRAIN_MJCF = str(REPO / "src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml")
CONV_MJCF = str(REPO / "src/holosoma_retargeting/holosoma_retargeting/models/x2/x2_29dof.xml")
SRC = str(FIX / "feetcom/orig_fixed/sub3_largebox_003_mj.npz")
SIDES = ("left", "right")
ARM7 = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
WAIST = ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")
UPPER = list(WAIST) + [f"{s}_{j}_joint" for s in SIDES for j in ARM7]
MU = 0.5
WP_BAND = 0.9 * 0.314

# robot.py (x2_ultra_29dof): effort limits (dof_effort_limit_list), PD gains, default pose; FastSAC PD target =
# default + tanh(a) * max(|lo - default|, |hi - default|)
EFFORT = {"waist_yaw": 118.0, "waist_pitch": 24.0, "waist_roll": 24.0, "shoulder_pitch": 36.0, "shoulder_roll": 36.0,
          "shoulder_yaw": 24.0, "elbow": 24.0, "wrist_yaw": 24.0, "wrist_pitch": 2.2, "wrist_roll": 2.2,
          "hip_pitch": 118.0, "hip_roll": 118.0, "hip_yaw": 118.0, "knee": 118.0, "ankle_pitch": 36.0, "ankle_roll": 24.0}
_PF90, _PF70, _PF52 = 6.06e-5 * 21.90582**2, 2.21e-5 * 20.0**2, 8.3e-6 * 19.42856**2
_W = (10.0 * 2.0 * np.pi) ** 2
KP = {"hip_pitch": _PF90 * _W, "hip_roll": _PF90 * _W, "hip_yaw": _PF90 * _W, "knee": _PF90 * _W, "ankle_pitch": _PF70 * _W,
      "ankle_roll": 30.0, "waist_yaw": _PF90 * _W, "waist_pitch": 40.0, "waist_roll": 40.0, "shoulder_pitch": _PF70 * _W,
      "shoulder_roll": _PF70 * _W, "shoulder_yaw": _PF52 * _W, "elbow": _PF52 * _W, "wrist_yaw": _PF52 * _W,
      "wrist_pitch": 20.0, "wrist_roll": 20.0}
KD = {"hip_pitch": 4 * _PF90 * 2 * np.pi * 10, "hip_roll": 4 * _PF90 * 2 * np.pi * 10, "hip_yaw": 4 * _PF90 * 2 * np.pi * 10,
      "knee": 4 * _PF90 * 2 * np.pi * 10, "ankle_pitch": 4 * _PF70 * 2 * np.pi * 10, "ankle_roll": 2.0,
      "waist_yaw": 4 * _PF90 * 2 * np.pi * 10, "waist_pitch": 5.0, "waist_roll": 5.0,
      "shoulder_pitch": 4 * _PF70 * 2 * np.pi * 10, "shoulder_roll": 4 * _PF70 * 2 * np.pi * 10,
      "shoulder_yaw": 4 * _PF52 * 2 * np.pi * 10, "elbow": 4 * _PF52 * 2 * np.pi * 10, "wrist_yaw": 4 * _PF52 * 2 * np.pi * 10,
      "wrist_pitch": 2.0, "wrist_roll": 2.0}
DEFAULT = {"left_hip_pitch_joint": -0.312, "left_knee_joint": 0.669, "left_ankle_pitch_joint": -0.363,
           "right_hip_pitch_joint": -0.312, "right_knee_joint": 0.669, "right_ankle_pitch_joint": -0.363,
           "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": -0.3,
           "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": -0.3}


def jtype(name):
    n = name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return n


class Ctx:
    def __init__(self, src=SRC):
        with np.load(src) as f:
            self.src = {k: np.array(f[k]) for k in f.files}
        self.q0 = self.src["joint_pos"].copy()
        self.T = len(self.q0)
        self.dt = 1.0 / float(self.src["fps"][0])
        BL.setup(self.src, TRAIN_MJCF, {"cap": 22.0, "load_margin": 1.2})
        self.m = E.train_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.names = [str(n) for n in self.src["joint_names"]]
        self.qi = {n: 7 + i for i, n in enumerate(self.names)}
        self.dof = {n: m.jnt_dofadr[m.joint(n).id] for n in self.names}
        lo = np.array([m.jnt_range[m.joint(n).id][0] for n in self.names])
        hi = np.array([m.jnt_range[m.joint(n).id][1] for n in self.names])
        self.lo, self.hi = lo, hi
        mid, rng = 0.5 * (lo + hi), hi - lo
        self.soft_lo, self.soft_hi = mid - 0.45 * rng, mid + 0.45 * rng
        dflt = np.array([DEFAULT.get(n, 0.0) for n in self.names])
        R = np.maximum(np.abs(lo - dflt), np.abs(hi - dflt))
        self.tlo, self.thi = dflt - R, dflt + R
        self.kp = np.array([KP[jtype(n)] for n in self.names])
        self.kd = np.array([KD[jtype(n)] for n in self.names])
        self.eff = np.array([EFFORT[jtype(n)] for n in self.names])
        self.upper_idx = [self.names.index(n) for n in UPPER]
        self.upper_dof = [self.dof[n] for n in UPPER]
        col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        bname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        self.col, self.bname = col, bname
        self.geom = {n: m.geom(n).id for n in ("left_hand_collision", "right_hand_collision", "left_thigh_collision",
                                                "right_thigh_collision", "left_shin_collision", "right_shin_collision")}
        self.hand_body = {s: m.body(f"{s}_wrist_roll_link").id for s in SIDES}
        self.thigh_body = {s: m.body(f"{s}_hip_yaw_link").id for s in SIDES}
        self.arm_geoms = {s: [g for g in col if bname(g).startswith(s) and any(k in bname(g) for k in ("shoulder_yaw", "elbow", "wrist"))]
                          for s in SIDES}
        self.leg_geoms = {s: [g for g in col if bname(g).startswith(s) and any(k in bname(g) for k in ("hip", "knee", "ankle"))]
                          for s in SIDES}
        self.body_geoms = [g for g in col if bname(g) in ("pelvis", "torso_link")]
        self.sole = [g for g in col if bname(g) in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.torso = m.body("torso_link").id

    # ---------------------------------------------------------------------------------------------------------
    def trunk_pose(self, t, theta, wpt=None, q=None):
        """Frame t of the source with the torso turned back by theta (rad) about its lateral axis; waist_pitch -> wpt
        (default min(soft band, clip)); the pelvis takes the rest about its own hip axis (legs below hips unchanged)."""
        q0 = self.q0[t]
        q = q0.copy() if q is None else q.copy()
        wp0 = q0[self.qi["waist_pitch_joint"]]
        if wpt is None:
            wpt = min(WP_BAND, wp0)
        delta = wp0 - wpt
        psi, yaw, roll = BL.trunk(t, theta, wpt, delta)
        q[[self.qi[n] for n in WAIST]] = yaw, wpt, roll
        rq = np.zeros(4)
        mujoco.mju_mulQuat(rq, q0[3:7], BL.rot(BL.Y_AXIS, -psi)[1])
        q[3:7] = rq / np.linalg.norm(rq)
        for s in SIDES:
            q[self.qi[f"{s}_hip_pitch_joint"]] = q0[self.qi[f"{s}_hip_pitch_joint"]] + psi
        return q

    def kin(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d

    def lean(self, q):
        d = self.kin(q)
        return float(np.degrees(np.arccos(np.clip(d.xmat[self.torso][8], -1, 1))))

    # ---------------------------------------------------------------------------------------------------------
    def envelope(self, q, qd=None):
        """Per-joint torque interval [lo, hi] (N m) the FastSAC PD + effort clip can give at joint state q (qd)."""
        jq = q[7:]
        qd = np.zeros_like(jq) if qd is None else qd
        hi = np.minimum(self.eff, self.kp * (self.thi - jq) - self.kd * qd)
        lo = np.maximum(-self.eff, self.kp * (self.tlo - jq) - self.kd * qd)
        return lo, hi

    def gravity(self, q, qv=None, qa=None, model=None):
        m = self.m if model is None else model
        d = mujoco.MjData(m)
        d.qpos[:] = q
        d.qvel[:] = 0 if qv is None else qv
        d.qacc[:] = 0 if qa is None else qa
        mujoco.mj_inverse(m, d)
        return d.qfrc_inverse.copy()

    def contact_jac(self, q, body, point):
        d = self.kin(q)
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, jp, None, point, body)
        return jp

    def support_lp(self, q, contacts, tau=None, waist_cap=None, nedge=8, lo_hi=None, minforce=None):
        """Contact forces (friction pyramid, MU) that minimise the max |tau_j| / envelope_j over the upper-body joints.
        contacts: list of (body_id, point_world, normal_world [unit, on the hand]). tau: generalized force needed
        without contacts (default: static gravity). Returns (max ratio, per-joint ratio, tau_upper, forces)."""
        tau = self.gravity(q) if tau is None else tau
        lo, hi = self.envelope(q) if lo_hi is None else lo_hi
        lo, hi = np.minimum(lo, -1e-3), np.maximum(hi, 1e-3)  # a velocity-shifted PD envelope may not contain 0
        lo_u, hi_u = lo[self.upper_idx], hi[self.upper_idx]
        g_u = tau[self.upper_dof]
        cols, edges = [], []
        for body, p, n in contacts:
            J = self.contact_jac(q, body, p)[:, self.upper_dof]
            t1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
            for k in range(nedge):
                a = 2 * np.pi * k / nedge
                e = n + MU * (np.cos(a) * t1 + np.sin(a) * t2)  # pyramid inscribed in the cone
                e /= np.linalg.norm(e)
                cols.append(J.T @ e)
                edges.append(e)
        nl = len(cols)
        if nl == 0:
            r = np.where(g_u >= 0, g_u / hi_u, g_u / lo_u)
            return float(r.max()), r, g_u, []
        A = np.array(cols).T  # tau_u = g_u - A lam
        # variables: lam (nl), s ; minimise s
        # g - A lam <= s hi  ->  -A lam - s hi <= -g ;  g - A lam >= s lo -> A lam + s lo <= g
        Aub = np.vstack([np.hstack([-A, -hi_u[:, None]]), np.hstack([A, lo_u[:, None]])])
        bub = np.concatenate([-g_u, g_u])
        c = np.zeros(nl + 1)
        c[-1] = 1.0
        c[:-1] = 1e-6  # tie-break: least total force
        bounds = [(0, None)] * nl + [(0, None)]
        if minforce is not None:
            # least total normal force with every ratio <= minforce[0] and waist pitch <= minforce[1] (N m)
            c = np.zeros(nl + 1)
            c[:-1] = [e @ cc for cc, e in zip([n for _, _, n in contacts for _ in range(nedge)], edges)]
            bounds = [(0, None)] * nl + [(minforce[0], minforce[0])]
            iwp = UPPER.index("waist_pitch_joint")
            lo_u = lo_u.copy()
            lo_u[iwp] = max(lo_u[iwp], -minforce[1] / minforce[0])
            Aub = np.vstack([np.hstack([-A, -hi_u[:, None]]), np.hstack([A, lo_u[:, None]])])
        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=bounds, method="highs")
        if res.status != 0:
            return np.inf, None, None, None
        lam = res.x[:-1]
        tu = g_u - A @ lam
        lo_o, hi_o = lo[self.upper_idx], hi[self.upper_idx]
        r = np.where(tu >= 0, tu / hi_o, tu / lo_o)
        forces = []
        k = 0
        for body, p, n in contacts:
            f = sum(lam[k + i] * edges[k + i] for i in range(nedge))
            forces.append(f)
            k += nedge
        return float(r.max()), r, tu, forces


# ----------------------------------------------------------------------------------------------------------------------
# hand-on-thigh contact geometry and the 7-DoF arm IK
R_THIGH, R_HAND, HAND_END = 0.065, 0.044, 0.14  # thigh / hand capsule radii; hand capsule distal end-cap centre (m)


def thigh_frame(C, d, side):
    """Thigh capsule axis point function and the in-plane basis (u0 = 'up' perpendicular to the axis, l = outward)."""
    b = C.thigh_body[side]
    R, p = d.xmat[b].reshape(3, 3), d.xpos[b]
    a = -R[:, 2]  # hip -> knee
    up = np.array([0, 0, 1.0]) - a[2] * a
    u0 = up / np.linalg.norm(up)
    l = np.cross(a, u0)
    # outward = towards the robot's own side (left leg -> +y of the pelvis)
    py = d.xmat[1].reshape(3, 3)[:, 1]
    if np.dot(l, py) * (1 if side == "left" else -1) < 0:
        l = -l
    return p, R, a, u0, l


def contact_target(C, d, side, s, alpha, gap, beta=0.0):
    """Contact on the thigh capsule: axis point at hip_yaw z = s; normal at angle alpha around the axis from the top
    (positive: outward) and, on the distal end-cap (s = -0.16), tilted by beta towards the knee along the axis."""
    p, R, a, u0, l = thigh_frame(C, d, side)
    P = p + R @ np.array([0, 0, s])
    n = np.cos(beta) * (np.cos(alpha) * u0 + np.sin(alpha) * l) + np.sin(beta) * a
    B = P + (R_THIGH + R_HAND + gap) * n
    return P, n, B


def hand_end(C, d, side):
    b = C.hand_body[side]
    R = d.xmat[b].reshape(3, 3)
    return d.xpos[b] + R @ np.array([0, 0, -HAND_END]), R[:, 2]


def clearance_pairs(C, side):
    """Arm geoms of `side` vs legs (both), pelvis/torso/head and the other arm; the hand-vs-own-thigh pair is the contact
    and is returned separately."""
    other = SIDES[1 - SIDES.index(side)]
    hand, thigh = C.geom[f"{side}_hand_collision"], C.geom[f"{side}_thigh_collision"]
    pairs = []
    for g1 in C.arm_geoms[side]:
        for g2 in C.leg_geoms["left"] + C.leg_geoms["right"] + C.body_geoms + C.arm_geoms[other]:
            if (g1, g2) != (hand, thigh):
                pairs.append((g1, g2))
    return pairs, (hand, thigh)


def arm_cols(C, side):
    return [C.qi[f"{side}_{j}_joint"] for j in ARM7]


def solve_arm(C, q, side, s, alpha, gap, xref, w_reg=0.05, w_al=0.25, clear=0.006, x0=None, bounds_band=0.9, w_ref=None,
              beta=0.0, elbow_drop=None, w_elb=3.0, xprev=None, w_prev=0.0, hand_thigh_min=None, floor_min=None,
              extra_bounds=None):
    """7-DoF arm IK: hand end-cap centre onto the thigh contact target, hand axis along the contact normal (force through
    the wrist centre), clearances, regularised towards xref. Returns (q, info)."""
    m, d = C.m, C.d
    cols = arm_cols(C, side)
    idx = [c - 7 for c in cols]
    half = 0.5 * bounds_band
    mid = 0.5 * (C.lo[idx] + C.hi[idx])
    rng = C.hi[idx] - C.lo[idx]
    lo, hi = mid - half * rng, mid + half * rng
    if extra_bounds is not None:  # widen the box to include these joint values (e.g. the source pose)
        lo, hi = np.minimum(lo, extra_bounds - 1e-6), np.maximum(hi, extra_bounds + 1e-6)
    pairs, ht = clearance_pairs(C, side)
    arm_g = C.arm_geoms[side]
    wr = np.full(7, w_reg) if w_ref is None else np.asarray(w_ref)
    qq = q.copy()
    d0 = C.kin(qq)
    P, n, B = contact_target(C, d0, side, s, alpha, gap, beta)  # the thigh does not move with the arm
    sh_b, el_b = m.body(f"{side}_shoulder_pitch_link").id, m.body(f"{side}_elbow_link").id

    def res(x):
        qq[cols] = x
        d = C.kin(qq)
        e, z = hand_end(C, d, side)
        near = [max(0.0, clear - mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None)) for g1, g2 in pairs]
        extra = []
        if hand_thigh_min is not None:
            extra.append(30 * max(0.0, hand_thigh_min - mujoco.mj_geomDistance(m, d, ht[0], ht[1], 0.1, None)))
        if floor_min is not None:
            extra.append(30 * max(0.0, floor_min - min(E.lowest_z(m, d, g) for g in arm_g)))
        if xprev is not None and w_prev > 0:
            extra.extend(w_prev * (x - xprev))
        if elbow_drop is not None:  # elbow at least elbow_drop below the shoulder (no 'chicken wing' up)
            extra.append(w_elb * max(0.0, d.xpos[el_b][2] - (d.xpos[sh_b][2] - elbow_drop)))
        return np.concatenate([10 * (e - B), w_al * (z - n), wr * (x - xref), 30 * np.array(near), extra])

    x0 = np.clip(xref if x0 is None else x0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=400)
    qq[cols] = sol.x
    d = C.kin(qq)
    e, z = hand_end(C, d, side)
    hand, thigh = C.geom[f"{side}_hand_collision"], C.geom[f"{side}_thigh_collision"]
    fromto = np.zeros(6)
    dist = mujoco.mj_geomDistance(m, d, hand, thigh, 0.2, fromto)
    cmin = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None) for g1, g2 in pairs)
    info = dict(pos_err=float(np.linalg.norm(e - B)), align_deg=float(np.degrees(np.arccos(np.clip(z @ n, -1, 1)))),
                gap=float(dist), clear=float(cmin), P=P, n=n, B=B, fromto=fromto.copy())
    return qq, info


def contact_from_geom(C, q, side):
    """Contact point (on the hand surface) and unit normal (thigh -> hand) from the hand / thigh capsule distance."""
    d = C.kin(q)
    hand, thigh = C.geom[f"{side}_hand_collision"], C.geom[f"{side}_thigh_collision"]
    ft = np.zeros(6)
    dist = mujoco.mj_geomDistance(C.m, d, hand, thigh, 0.3, ft)
    ph, pt = ft[:3], ft[3:]
    n = ph - pt
    n /= np.linalg.norm(n)
    return ph, n, dist


def solve_arm_flex(C, q, side, gap, s_pref, alpha_pref, xpost, w_post, x0=None, xprev=None, w_prev=0.05, w_loc=2.0,
                   w_al=0.4, clear=0.006, band=0.86, floor_min=0.04, elbow_drop=0.05, w_elb=3.0, hip_ok=False):
    """Flexible 7-DoF hand-on-thigh IK: the hand capsule comes to `gap` from its thigh capsule (wherever on the hand),
    the hand axis lines up with the actual contact normal (thigh -> hand: the normal force then passes through the
    wrist centre), the thigh-side contact point is pulled softly towards the preferred spot (axis z = s_pref, alpha_pref
    outward from the top), clearances / floor / elbow-below-shoulder hinges, joints inside `band` of their range."""
    m, d = C.m, C.d
    cols = arm_cols(C, side)
    idx = [c - 7 for c in cols]
    mid = 0.5 * (C.lo[idx] + C.hi[idx])
    rng = C.hi[idx] - C.lo[idx]
    lo, hi = mid - 0.5 * band * rng, mid + 0.5 * band * rng
    pairs, ht = clearance_pairs(C, side)
    hipg = m.geom(f"{side}_hip_collision").id
    if hip_ok:  # the hand may rest on the hip capsule (hip_roll_link) as well as on the thigh
        pairs = [p for p in pairs if p != (ht[0], hipg)]
    arm_g = C.arm_geoms[side]
    qq = q.copy()
    d0 = C.kin(qq)
    P, n, _ = contact_target(C, d0, side, s_pref, alpha_pref, 0.0)
    pref = P + R_THIGH * n
    sh_b, el_b = m.body(f"{side}_shoulder_pitch_link").id, m.body(f"{side}_elbow_link").id
    ft = np.zeros(6)

    def res(x):
        qq[cols] = x
        d = C.kin(qq)
        dist = mujoco.mj_geomDistance(m, d, ht[0], ht[1], 1.0, ft)
        pt_thigh = ft[3:].copy()
        if hip_ok:
            ft2 = np.zeros(6)
            d2 = mujoco.mj_geomDistance(m, d, ht[0], hipg, 1.0, ft2)
            if d2 < dist:
                dist, ft[:] = d2, ft2
        ph, pt = ft[:3].copy(), ft[3:].copy()
        nn = ph - pt
        nn = nn / max(np.linalg.norm(nn), 1e-9)
        z = d.xmat[C.hand_body[side]].reshape(3, 3)[:, 2]
        near = [max(0.0, clear - mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None)) for g1, g2 in pairs]
        extra = [30 * max(0.0, (gap - 0.0005) - dist)]
        if hip_ok:
            extra.append(30 * max(0.0, (gap - 0.0005) - mujoco.mj_geomDistance(m, d, ht[0], hipg, 0.1, None)))
        extra.append(30 * max(0.0, floor_min - min(E.lowest_z(m, d, g) for g in arm_g)))
        extra.append(w_elb * max(0.0, d.xpos[el_b][2] - (d.xpos[sh_b][2] - elbow_drop)))
        r = [[10 * (dist - gap)], w_loc * (pt_thigh - pref), w_al * (z - nn), w_post * (x - xpost), 30 * np.array(near), extra]
        if xprev is not None and w_prev > 0:
            r.append(w_prev * (x - xprev))
        return np.concatenate(r)

    x0 = np.clip(xpost if x0 is None else x0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=600)
    qq[cols] = sol.x
    d = C.kin(qq)
    dist = mujoco.mj_geomDistance(m, d, ht[0], ht[1], 1.0, ft)
    on = "thigh"
    if hip_ok:
        ft2 = np.zeros(6)
        d2 = mujoco.mj_geomDistance(m, d, ht[0], hipg, 1.0, ft2)
        if d2 < dist:
            dist, ft[:], on = d2, ft2, "hip"
    ph, pt = ft[:3].copy(), ft[3:].copy()
    nn = (ph - pt) / max(np.linalg.norm(ph - pt), 1e-9)
    z = d.xmat[C.hand_body[side]].reshape(3, 3)[:, 2]
    # where on the thigh: axis coordinate of the contact point (hip_yaw z)
    b = C.thigh_body[side]
    zloc = (d.xmat[b].reshape(3, 3).T @ (pt - d.xpos[b]))[2]
    cmin = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.1, None) for g1, g2 in pairs)
    info = dict(gap=float(dist), align_deg=float(np.degrees(np.arccos(np.clip(z @ nn, -1, 1)))),
                loc_err=float(np.linalg.norm(pt - pref)), s=float(zloc), clear=float(cmin), pos_err=float(abs(dist - gap)),
                on_hip=float(on == "hip"))
    return qq, info
