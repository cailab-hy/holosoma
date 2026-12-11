#!/usr/bin/env python3
"""kick2: the kicking foot and the posture of the policy against its reference around the two kicks (complete envs).

Per clip frame (median over the envs): lowest sole point of the kicking foot (policy / reference), share of envs whose
kicking foot is loaded, pelvis tilt from vertical, stance-leg hip pitch, kicking-leg hip roll (policy / reference).

usage: python kick_detail.py ROLLOUT.npz [ROLLOUT.npz ...]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_reference_rules/landing_check")
from analyze_landing import PRE, THR, qmat, reference, sole_state  # noqa: E402

KICKS = {"kick 1 (left foot)": ("L", "R", 85, 150), "kick 2 (right foot)": ("R", "L", 195, 262)}
NAME = {"L": "left", "R": "right"}


def main(path):
    d = np.load(path, allow_pickle=True)
    T, K, E = d["kin"].shape[:3]
    kb = [str(b) for b in d["kin_bodies"]]; fb = [str(b) for b in d["foot_bodies"]]; dn = [str(j) for j in d["dof_names"]]
    ref = reference(str(d["motion_file"]))
    rq = {j: ref["q"][:, ref["joint_names"].index(j)] for j in dn}
    rtilt = np.degrees(np.arccos(np.clip(qmat(ref["pelvis_quat"].astype(float))[:, 2, 2], -1, 1)))
    step, dones = d["step"], d["dones"]
    t_done = np.where(dones.any(0), dones.argmax(0), T - 1)
    ok = np.flatnonzero(dones.any(0) & (step[t_done, np.arange(E)] >= int(d["motion_steps"]) - 3))
    print(f"\n=== {path}\n complete envs {len(ok)} / {E}")
    kin0 = d["kin"][:, 0]  # state at the start of each control step (T, E, bodies, 13)
    fn = np.linalg.norm(d["fxyz"], axis=-1).max(1)  # (T, E, foot bodies): max over the 4 physics steps
    ptilt = np.degrees(np.arccos(np.clip(qmat(kin0[:, :, kb.index("pelvis"), 3:7].astype(float))[..., 2, 2], -1, 1)))
    for label, (sw, st, f0, f1) in KICKS.items():
        fk = kin0[:, :, kb.index(f"{NAME[sw]}_ankle_roll_link")]
        pts, _, _, tilt = sole_state(fk[..., 0:3], fk[..., 3:7])
        low = pts[..., 2].min(-1) - 0.003
        loaded = fn[:, :, fb.index(f"{NAME[sw]}_ankle_roll_link")] > THR
        hp, hr = dn.index(f"{NAME[st]}_hip_pitch_joint"), dn.index(f"{NAME[sw]}_hip_roll_joint")
        rows, apex_p, apex_f = [], [], []
        for e in ok:
            m = (step[:, e] - PRE >= f0) & (step[:, e] - PRE <= f1) & (np.arange(T) <= t_done[e])
            apex_p.append(low[m, e].max()); apex_f.append((step[m, e] - PRE)[low[m, e].argmax()])
        rl = ref[sw]["low"] - ref["floor"]
        ra = int(rl[f0:f1 + 1].argmax()) + f0
        print(f" {label}: apex policy {100 * np.median(apex_p):.0f} cm (p10~p90 {100 * np.quantile(apex_p, 0.1):.0f}~{100 * np.quantile(apex_p, 0.9):.0f}) at frame {np.median(apex_f):.0f}"
              f" | reference {100 * rl[ra]:.0f} cm at frame {ra}")
        print("   frame | sole low cm policy (p10~p90) / ref | loaded % | sole tilt policy / ref | pelvis tilt policy / ref | stance hip pitch policy / ref | kick hip roll policy / ref")
        for f in range(f0, f1 + 1, 4):
            v = {k: [] for k in ("low", "ld", "tilt", "pt", "hp", "hr")}
            for e in ok:
                t = np.flatnonzero((step[: t_done[e] + 1, e] - PRE) == f)
                if not len(t):
                    continue
                t = int(t[-1])
                v["low"].append(low[t, e]); v["ld"].append(loaded[t, e]); v["tilt"].append(tilt[t, e]); v["pt"].append(ptilt[t, e])
                tq = max(t - 1, 0)  # q is logged after the step: q[t - 1] is the state at the start of step t
                v["hp"].append(d["q"][tq, e, hp]); v["hr"].append(d["q"][tq, e, hr])
            if not v["low"]:
                continue
            print(f"   {f:5d} | {100 * np.median(v['low']):5.1f} ({100 * np.quantile(v['low'], 0.1):4.1f}~{100 * np.quantile(v['low'], 0.9):5.1f}) / {100 * rl[f]:5.1f} | "
                  f"{100 * np.mean(v['ld']):3.0f} | {np.median(v['tilt']):4.0f} / {ref[sw]['tilt'][f]:4.0f} | {np.median(v['pt']):4.0f} / {rtilt[f]:4.0f} | "
                  f"{np.degrees(np.median(v['hp'])):5.0f} / {np.degrees(rq[dn[hp]][f]):5.0f} | {np.degrees(np.median(v['hr'])):5.0f} / {np.degrees(rq[dn[hr]][f]):5.0f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
