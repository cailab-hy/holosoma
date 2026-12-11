"""Heel lift, foot support and dynamic waist demand of the X2 largebox reference variants, 48 Nm waist conditions.

W48 COPY of validation/results/x2_largebox_reference_fix/check_support_dynamics.py (2026-12-10). Changes: the clip list
(orig, feetcom/orig_fixed, feetcom/cap22_fixed, lean_cap35, cap35_fixed, variant_dyn_tol2.5/*), the import path of check_largebox_reference,
and the PD envelope min(24, 40(q+0.314)+5 qd) - 0.33 -> min(48, 40(q+0.64)+5 qd) - 0.33 (kp 40, kd 5 unchanged).

usage (retargeting python, repo root): python validation/results/x2_reference_rules/largebox/tools/check_support_dynamics_w48.py [OUT.npz]

Per frame on the training MJCF (contacts off): for each foot, the sole capsule end points (bottom z = end point z - radius),
split into heel (rear) and toe (front) along the foot's x axis; static CoM (subtree of the root) projected on the floor;
- strict support: hull of end points whose bottom is within 5 mm of the floor,
- flat support: hull of all sole end points (what support would be if the policy put the heels down),
CoM margin = signed distance from the CoM to the hull boundary (positive inside); a 1-2 point "hull" is a segment / point.
Also SG21 inverse-dynamics waist-pitch demand vs the PD envelope min(48, 40(q+0.64)+5 qd) - 0.33 (holding direction).
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
FIX = HERE.parents[2] / "x2_largebox_reference_fix"  # validation/results/x2_largebox_reference_fix
OUT = HERE.parent  # validation/results/x2_reference_rules/largebox
sys.path.insert(0, str(FIX))
import check_largebox_reference as E  # noqa: E402

FPS = 50.0


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def margin(p, pts):
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) == 0:
        return np.nan
    if len(pts) <= 2:
        return -seg_dist(p, pts[0], pts[-1])
    try:
        h = ConvexHull(pts)
    except Exception:
        # collinear
        d = pts - pts.mean(0)
        u = np.linalg.svd(d)[2][0]
        s = d @ u
        return -seg_dist(p, pts[s.argmin()], pts[s.argmax()])
    eq = h.equations  # n.x + c <= 0 inside
    v = eq[:, :2] @ p + eq[:, 2]
    if (v <= 0).all():
        return -v.max()
    hp = pts[h.vertices]
    return -min(seg_dist(p, hp[i], hp[(i + 1) % len(hp)]) for i in range(len(hp)))


def analyse(path, m, d):
    mo = np.load(path)
    q = mo["joint_pos"].astype(float)
    T = len(q)
    foot_geoms = {}
    for side in ("left", "right"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        foot_geoms[side] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
                            and (m.geom_contype[g] or m.geom_conaffinity[g])]
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    wpj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
    wpa, wpd = m.jnt_qposadr[wpj], m.jnt_dofadr[wpj]
    out = {k: np.zeros(T) for k in ("heelL", "toeL", "heelR", "toeR", "m_strict", "m_flat", "wp")}
    for t in range(T):
        d.qpos[:] = q[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        com = d.subtree_com[root][:2].copy()
        allp, strict = [], []
        for side, gs in foot_geoms.items():
            ends = []
            for g in gs:
                R = d.geom_xmat[g].reshape(3, 3)
                for s in (-1, 1):
                    e = d.geom_xpos[g] + s * R[:, 2] * m.geom_size[g][1]
                    ends.append((e, e[2] - m.geom_size[g][0]))
            fx = d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")].reshape(3, 3)[:, 0]
            proj = np.array([e[0] @ fx for e in ends])
            zb = np.array([e[1] for e in ends])
            rear, front = proj < np.median(proj), proj >= np.median(proj)
            out[f"heel{side[0].upper()}"][t] = zb[rear].min()
            out[f"toe{side[0].upper()}"][t] = zb[front].min()
            for (e, z) in ends:
                allp.append(e[:2])
                if z < 0.005:
                    strict.append(e[:2])
        out["m_strict"][t] = margin(com, np.array(strict)) if strict else np.nan
        out["m_flat"][t] = margin(com, np.array(allp))
        out["wp"][t] = q[t, wpa]
    # SG21 inverse dynamics (joint limits / friction / contacts off), converter-independent derivatives
    qs = q.copy()
    qv = np.zeros((T, m.nv))
    for t in range(T):
        a, b = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qv[t], (b - a) / FPS, q[a], q[b])
    qv_s = savgol_filter(qv, 21, 3, axis=0, mode="interp")
    qa_s = savgol_filter(qv, 21, 3, deriv=1, delta=1 / FPS, axis=0, mode="interp")
    tau = np.zeros(T)
    for t in range(T):
        d.qpos[:] = qs[t]
        d.qvel[:] = qv_s[t]
        d.qacc[:] = qa_s[t]
        mujoco.mj_inverse(m, d)
        tau[t] = d.qfrc_inverse[wpd]
    # static sign: holding direction = sign of the static load in the original deep stoop
    out["tau_dyn"] = tau
    out["wpd"] = qv_s[:, wpd]
    return out


def main():
    m = E.train_model()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d = mujoco.MjData(m)
    clips = {"orig": str(FIX / "sub3_largebox_003_mj.orig.npz"),
             "orig_fixed": str(FIX / "feetcom" / "orig_fixed" / "sub3_largebox_003_mj.npz"),
             "cap22_fixed": str(FIX / "feetcom" / "cap22_fixed" / "sub3_largebox_003_mj.npz"),
             "lean_cap35": str(OUT / "lean_cap35" / "sub3_largebox_003_mj.npz"),
             "cap35_fixed": str(OUT / "cap35_fixed" / "sub3_largebox_003_mj.npz"),
             "variant_dyn_tol2.5/lean_cap35": str(OUT / "variant_dyn_tol2.5" / "lean_cap35" / "sub3_largebox_003_mj.npz"),
             "variant_dyn_tol2.5/cap35_fixed": str(OUT / "variant_dyn_tol2.5" / "cap35_fixed" / "sub3_largebox_003_mj.npz")}
    res = {k: analyse(v, m, d) for k, v in clips.items()}
    sgn = np.sign(np.median(res["orig"]["tau_dyn"][20:70]))
    W = {"s1 deep 15-74": (15, 75), "s1 heel 32-55": (32, 56), "s2 deep 240-299": (240, 300), "s2 heel 284-299": (284, 300),
         "carry 115-195": (115, 196)}
    print("heel/toe bottom z (cm, min over both feet of each) and CoM margins (cm, + inside)")
    for k, r in res.items():
        print(f"== {k}")
        for w, (a, b) in W.items():
            s = slice(a, b)
            heel = np.maximum(r["heelL"][s], r["heelR"][s])
            toe = np.maximum(r["toeL"][s], r["toeR"][s])
            print(f"  {w:16s} heel z max {heel.max()*100:5.2f} (p50 {np.median(heel)*100:5.2f}) | toe z max {toe.max()*100:5.2f}"
                  f" | strict margin min {np.nanmin(r['m_strict'][s])*100:6.2f} p50 {np.nanmedian(r['m_strict'][s])*100:6.2f}"
                  f" | flat-foot margin min {np.nanmin(r['m_flat'][s])*100:6.2f}")
        hold = sgn * r["tau_dyn"]
        cap = np.minimum(48, 40 * (r["wp"] + 0.64) + 5 * sgn * r["wpd"]) - 0.33
        over = hold - cap
        print(f"  SG21 waist demand: max {hold.max():.1f} Nm, frames over PD envelope {int((over > 0).sum())}, max excess {over.max():.2f} Nm"
              f" | frames with waist_pitch > 0.2826: {int((r['wp'] > 0.2826).sum())}")
    if len(sys.argv) > 1:
        np.savez(sys.argv[1], **{f"{k.replace('/', '_')}_{kk}": v for k, r in res.items() for kk, v in r.items()})


if __name__ == "__main__":
    main()
