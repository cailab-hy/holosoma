#!/usr/bin/env python3
"""One env of a measure_wbt_rollout.py rollout as a reference-style clip (fps, joint_pos = root xyz + quat wxyz + joints,
joint_names), so render_reference_compare.py can draw the policy next to its reference.

Clip frame f takes the state after the control step that tracked motion step f + 99 (the state the tracking reward
compares with reference frame f). The env origin (pelvis at the reset minus the first reference frame) is removed. Frames after a termination repeat the last state.
The env is the complete one whose score (given per env in SCORES.json, e.g. landing speed) is the median, or --env N.

usage: python export_rollout_clip.py ROLLOUT.npz OUT.npz [--env N] [--landing-json landing.json --name NAME]
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("rollout"); ap.add_argument("out")
ap.add_argument("--env", type=int, default=None)
ap.add_argument("--landing-json", default=None); ap.add_argument("--name", default=None)
ap.add_argument("--group-frame", type=float, default=None, help="pick by the touchdown nearest this clip frame (default: mean of all)")
a = ap.parse_args()
d = np.load(a.rollout, allow_pickle=True)
ref = np.load(str(d["motion_file"]) if str(d["motion_file"]).startswith("/") else "/home/cai/holosoma/src/holosoma/" + str(d["motion_file"]), allow_pickle=True)
Tc = len(ref["joint_pos"])
step, dones = d["step"], d["dones"]
T, E = step.shape
env = a.env
if env is None:
    r = next(x for x in json.load(open(a.landing_json)) if x["name"] == a.name)
    score = {}
    for e in r["complete_envs"]:
        ev = [x for x in r["events"] if x["env"] == e and x["frame"] >= 0]
        if a.group_frame is not None:
            ev = sorted(ev, key=lambda x: abs(x["frame"] - a.group_frame))[:1]
            ev = [x for x in ev if abs(x["frame"] - a.group_frame) < 15]
        if ev:
            score[e] = float(np.mean([x["vz"] for x in ev]))
    order = sorted(score, key=score.get)
    env = order[len(order) // 2]
    print(f"env {env}: score {score[env]:.2f} m/s (median of {len(order)} complete envs, range {score[order[0]]:.2f}..{score[order[-1]]:.2f})")
t_done = int(dones[:, env].argmax()) if dones[:, env].any() else T - 1
root, q = d["root"][:, env], d["q"][:, env]
# env origin: pelvis position at the reset (start of the first physics step) minus the first reference frame
kb = [str(b) for b in d["kin_bodies"]]
org = np.zeros(3)
org[:2] = d["kin"][0, 0, env, kb.index("pelvis"), :2] - np.asarray(ref["joint_pos"])[0, :2]
jp = np.zeros((Tc, 7 + q.shape[1]))
last = None
for f in range(Tc):
    t = np.flatnonzero((step[: t_done + 1, env] == f + 99))
    if len(t):
        last = int(t[-1])
    if last is None:
        last = 0
    jp[f, :3] = root[last, :3] - org
    jp[f, 3:7] = root[last, [6, 3, 4, 5]]
    jp[f, 7:] = q[last]
np.savez(a.out, fps=np.array(50.0), joint_pos=jp, joint_names=d["dof_names"], env=np.array(env))
print("wrote", a.out, jp.shape)
