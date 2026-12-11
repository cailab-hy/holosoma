#!/usr/bin/env python3
"""Roll out a whole-body-tracking teacher checkpoint from the first motion step and log what is needed to judge its
landings: foot pose / velocity and foot contact forces at every physics step (200 Hz), PD torque demand, joints, bodies.

Setup (the run's own eval config: saved holosoma_config.yaml next to the checkpoint + eval_overrides; nothing in the
repo is changed):
  * eval mode: every env starts at motion step 0 (default-pose prepend first) and restarts there after a termination
  * contact_sensor_history_length = control_decimation (4), so every physics step is read
  * headless, the policy acts with its deterministic output (get_inference_policy)
  * algo.config.offline_dataset_path is pointed at a scratch file (the collection run's data set is never opened)
  * the terminations of the run stay on; only the first episode of each env is meant to be analysed. An env waits a
    random number of control steps at motion step 0 before the clock starts (freeze_at_timestep_zero_prob), so the
    rollout is 150 control steps longer than the motion; a done at the last motion step is the motion end

Timing. Control step t runs physics steps 4t .. 4t+3. Arrays with a (T, 4, ...) shape hold the state at the START of
each physics step (inside the PD torque call, before the step); fxyz[t, k] is the contact force reported after physics
step 4t+k. So when the force of a foot rises in physics step i, kin[i] is its last pre-contact state.

Logged
  per physics step (T, 4, E, ...):
    kin        bodies KIN_BODIES: pos (3), quat wxyz (4), linear velocity (3), angular velocity (3), world frame
    fxyz       net contact force on the foot bodies FOOT_BODIES (N, world frame)
    tau_pd     unclipped PD torque kp (target - q) - kd qd, holosoma dof order (actuator kp / kd scales included)
    tau        torque applied after the effort clip
  per control step (T, E, ...), after the step unless noted:
    step       motion time step of the reference frame the policy was tracking in this step (before the step)
    q, qd, action, target, root (pos 3, quat xyzw 4, lin vel 3, ang vel 3), dones, body_pos (all bodies),
    contact_max (max |F| over the 4 physics steps, all bodies), err_body_pos_max / mean
  constants: dof_names, body_names, kin_bodies, foot_bodies, effort_limit, p_gains, d_gains, default_dof_pos,
    dof_pos_lower / upper, env_origins, motion_file, motion_steps, kp_scale, kd_scale

usage (repo root, after `source scripts/source_isaacsim_setup.sh`):
  python validation/results/x2_reference_rules/landing_check/measure_wbt_rollout.py \
      --checkpoint logs/WholeBodyTracking/<run>/model_0010000.pt --out OUT.npz [--num-envs 64] [--seed 0]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRATCH = Path("/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/landing_check")
KIN_WANTED = ["pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-steps", type=int, default=150,
                    help="control steps after the motion length (envs wait a random time at motion step 0: freeze_at_timestep_zero_prob)")
    args, rest = ap.parse_known_args()
    if rest:
        print(f"ignoring extra args {rest}", file=sys.stderr)

    from holosoma.utils.eval_utils import CheckpointConfig, init_eval_logging, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

    init_eval_logging()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ckpt = str(Path(args.checkpoint).resolve())
    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=ckpt))
    cfg = saved_cfg.get_eval_config()
    sim = cfg.simulator.config
    decim = sim.sim.control_decimation
    cfg = dataclasses.replace(
        cfg,
        simulator=dataclasses.replace(cfg.simulator, config=dataclasses.replace(sim, contact_sensor_history_length=decim)),
        training=dataclasses.replace(cfg.training, num_envs=args.num_envs, headless=True, seed=args.seed),
        algo=dataclasses.replace(
            cfg.algo,
            config=dataclasses.replace(cfg.algo.config, offline_dataset_path=str(SCRATCH / "unused_dataset.h5")),
        ),
    )

    env, device, app = setup_simulation_environment(cfg)
    import torch

    algo = get_class(cfg.algo._target_)(device=device, env=env, config=cfg.algo.config, log_dir=str(SCRATCH / "algo_log"),
                                        multi_gpu_cfg=None)
    algo.setup()
    algo.load(ckpt)
    if hasattr(algo, "_eval_mode"):
        algo._eval_mode()
    actor_obs_keys = list(getattr(algo, "actor_obs_keys", None) or algo.config.actor_obs_keys)
    env.set_is_evaluating()
    policy = algo.get_inference_policy()
    obs = env.reset_all()

    s = env.simulator
    E, ndof = args.num_envs, env.num_dof
    mc = env.command_manager.get_state("motion_command")
    motion_steps = int(mc.motion.time_step_total)
    T = motion_steps + args.extra_steps
    names_b = list(s.body_names)
    kin_names = [n for n in KIN_WANTED if n in names_b]
    foot_names = [n for n in names_b if "ankle_roll" in n or "foot" in n]
    bid = torch.as_tensor(list(s.body_ids), device=device, dtype=torch.long)
    il_kin = bid[torch.tensor([names_b.index(n) for n in kin_names], device=device)]
    foot_idx = torch.tensor([names_b.index(n) for n in foot_names], device=device, dtype=torch.long)
    print("bodies:", names_b)
    print("kin bodies:", kin_names, "| foot bodies:", foot_names, "| motion steps:", motion_steps, "| rollout steps:", T)

    term = env.action_manager.get_term("joint_control")
    rc = env.robot_config
    assert rc.control.control_type == "P", rc.control.control_type
    tau_pd_buf = torch.zeros(decim, E, ndof, device=device)
    tau_buf = torch.zeros(decim, E, ndof, device=device)
    kin_buf = torch.zeros(decim, E, len(kin_names), 13, device=device)
    hook = {"sub": 0}
    orig_compute = term._compute_torques

    def compute_torques_logged(actions):
        scaled = actions * term.action_scales
        tau_pd = term._kp_scale * term.p_gains * (scaled + env.default_dof_pos - s.dof_pos) \
            - term._kd_scale * term.d_gains * s.dof_vel
        tau = orig_compute(actions)
        k = hook["sub"]
        if k < decim:
            tau_pd_buf[k] = tau_pd
            tau_buf[k] = tau
            d = s._robot.data
            kin_buf[k, :, :, 0:3] = d.body_pos_w[:, il_kin]
            kin_buf[k, :, :, 3:7] = d.body_quat_w[:, il_kin]
            kin_buf[k, :, :, 7:10] = d.body_lin_vel_w[:, il_kin]
            kin_buf[k, :, :, 10:13] = d.body_ang_vel_w[:, il_kin]
        hook["sub"] = k + 1
        return tau

    term._compute_torques = compute_torques_logged

    f32 = np.float32
    nb = len(names_b)
    buf = dict(
        kin=np.zeros((T, decim, E, len(kin_names), 13), f32), fxyz=np.zeros((T, decim, E, len(foot_names), 3), f32),
        tau_pd=np.zeros((T, decim, E, ndof), f32), tau=np.zeros((T, decim, E, ndof), f32),
        step=np.zeros((T, E), np.int32), q=np.zeros((T, E, ndof), f32), qd=np.zeros((T, E, ndof), f32),
        action=np.zeros((T, E, ndof), f32), target=np.zeros((T, E, ndof), f32), root=np.zeros((T, E, 13), f32),
        dones=np.zeros((T, E), bool), body_pos=np.zeros((T, E, nb, 3), f32), contact_max=np.zeros((T, E, nb), f32),
        err_body_pos_max=np.zeros((T, E), f32), err_body_pos_mean=np.zeros((T, E), f32),
    )
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            buf["step"][t] = mc.time_steps.cpu().numpy()
            a = policy({"actor_obs": torch.cat([obs[k] for k in actor_obs_keys], dim=1)})
            hook["sub"] = 0
            obs, _, done, extras = env.step({"actions": a})
            assert hook["sub"] == decim, hook["sub"]
            aa = term._actions_after_delay
            buf["action"][t] = a.cpu().numpy()
            buf["target"][t] = (aa * term.action_scales + env.default_dof_pos).cpu().numpy()
            buf["tau_pd"][t] = tau_pd_buf.cpu().numpy()
            buf["tau"][t] = tau_buf.cpu().numpy()
            buf["kin"][t] = kin_buf.cpu().numpy()
            h = s.contact_forces_history[:, :decim].flip(1)  # oldest physics step first: (E, 4, bodies, 3)
            buf["fxyz"][t] = h[:, :, foot_idx].permute(1, 0, 2, 3).cpu().numpy()
            buf["contact_max"][t] = h.norm(dim=-1).max(dim=1).values.cpu().numpy()
            buf["q"][t] = s.dof_pos.cpu().numpy()
            buf["qd"][t] = s.dof_vel.cpu().numpy()
            buf["root"][t] = s.robot_root_states[:].cpu().numpy()
            buf["dones"][t] = done.bool().cpu().numpy()
            buf["body_pos"][t] = s._rigid_body_pos.cpu().numpy()
            log = getattr(env, "extras", {}) or {}
            for key in ("err_body_pos_max", "err_body_pos_mean"):
                v = None
                for src in (extras, log, extras.get("to_log", {}) if isinstance(extras, dict) else {}):
                    if isinstance(src, dict) and isinstance(src.get(key), torch.Tensor) and src[key].numel() == E:
                        v = src[key]
                        break
                if v is not None:
                    buf[key][t] = v.reshape(E).cpu().numpy()
            if t % 100 == 0:
                print(f"step {t}/{T}  dones so far {int(buf['dones'][: t + 1].any(0).sum())}/{E}  {time.time() - t0:.0f}s",
                      flush=True)

    def npy(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    import re

    m = re.search(r"^\s*motion_file:\s*(\S+)", (Path(ckpt).parent / "holosoma_config.yaml").read_text(), re.M)
    motion_file = m.group(1) if m else ""
    const = dict(
        dof_names=np.array(list(env.dof_names)), body_names=np.array(names_b), kin_bodies=np.array(kin_names),
        foot_bodies=np.array(foot_names), effort_limit=npy(env.torque_limits).reshape(-1)[-ndof:],
        p_gains=npy(term.p_gains).reshape(-1)[-ndof:], d_gains=npy(term.d_gains).reshape(-1)[-ndof:],
        kp_scale=npy(term._kp_scale), kd_scale=npy(term._kd_scale), default_dof_pos=npy(env.default_dof_pos).reshape(-1)[-ndof:],
        dof_pos_lower=np.array(list(rc.dof_pos_lower_limit_list), f32), dof_pos_upper=np.array(list(rc.dof_pos_upper_limit_list), f32),
        effort_limit_cfg=np.array(list(rc.dof_effort_limit_list), f32), env_origins=npy(s.env_origins),
        motion_file=np.array(motion_file), motion_steps=np.array(motion_steps), checkpoint=np.array(ckpt),
        control_dt=np.array(float(env.dt)), decimation=np.array(decim), seed=np.array(args.seed),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **buf, **const)
    first_done = np.where(buf["dones"].any(0), buf["dones"].argmax(0), T)
    meta = dict(checkpoint=ckpt, motion_file=motion_file, num_envs=E, steps=T, motion_steps=motion_steps, seed=args.seed,
                first_done_step_hist={str(k): int(v) for k, v in zip(*np.unique(first_done, return_counts=True))},
                wall_s=round(time.time() - t0, 1))
    json.dump(meta, open(out.with_suffix(".json"), "w"), indent=1)
    print(json.dumps(meta))
    close_simulation_app(app)


if __name__ == "__main__":
    main()
