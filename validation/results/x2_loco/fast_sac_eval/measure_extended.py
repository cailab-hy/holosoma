#!/usr/bin/env python3
"""Extended simulation measurements of an X2 loco checkpoint (PPO or FastSAC): joints, torques, actions, feet, base,
optionally under external pushes. Extends ../foot_impact/measure_foot_impact.py (which is left unchanged); the output
keeps all of its keys, so ../foot_impact/analyze_foot_impact.py also runs on these files.

Setup (on top of the run's own eval config, i.e. saved holosoma_config.yaml + eval_overrides):
  * flat plane (terrain_locomotion_plane) by default; --terrain train keeps the run's terrain mix
  * contact_sensor_history_length = control_decimation (4), so every 200 Hz physics step is read
  * headless; startup randomization (mass, CoM, friction, kp/kd +-10 %, action delay 0-1 step) kept as in training
  * one block of envs per command group; commands are overwritten before every control step (50 Hz)
  * FastSAC acts with its deterministic tanh mean (get_inference_policy)

What is logged in addition to measure_foot_impact.py
  per control step (T, E, ...):
    q, qd                 joint position / velocity (rad, rad/s), holosoma dof order (= dof_names)
    action                policy output (env action units; target = default + action_scale * action)
    action_applied        the action the PD loop used this step (after the action clip and the 0-1 step delay)
    target                PD position target = default_dof_pos + action_scales * action_applied (rad)
    tau_isaaclab          IsaacLab articulation data.applied_torque at the last physics step (cross-check)
    foot_quat             ankle_roll_link orientation, xyzw, world frame
    foot_angvel           ankle_roll_link angular velocity, world frame
    (foot_pos, foot_vel, cp_pos, cp_vel, root, dones, cmd, phase as in measure_foot_impact.py)
    time_outs             timeout flag (never set: eval episode length is 100000 s)
    term_contact_max      max |F| (N) on the termination bodies (pelvis/torso/shoulder/hip), the done signal
    knee_contact_max      max |F| (N) on the knee links (no termination on knees)
  per physics step (T, decim, E, ...):
    tau_pd                unclipped PD torque kp*(target - q) - kd*qd (N m), recomputed with the same tensors
                          holosoma uses (actuator kp/kd scales included)
    tau                   torque holosoma applies after clipping to the effort limits (N m)
    fxyz                  foot (ankle_roll_link) net contact force, world frame (N)
  per env: masses, kp_scale, kd_scale, action_delay (control steps)
  per joint: dof_names, effort_limit, hard and soft position limits, default_dof_pos, p_gains, d_gains,
             action_scales, actor_action_scale (FastSAC tanh scaling, action = tanh(mean) * actor_action_scale)
  pushes (push preset): push_step (E, P) control step whose post-physics update applied the push (-1: none),
             push_vec (E, P, 2) world xy velocity used, push_pre_vel / push_post_vel (E, P, 3) base velocity before /
             after, push_phase (E, P) gait phase of the left foot, push_alive_steps (E, P) episode length at the push

How torques are produced (holosoma explicit PD, not an IsaacLab implicit actuator):
  holosoma JointPositionActionTerm._compute_torques runs at every physics step (decimation 4):
  tau = kp_scale*kp*(a*scale + default - q) - kd_scale*kd*qd, then clip(tau, -effort_limit, +effort_limit) when
  robot.control.clip_torques (true here). The clipped torque goes to IsaacLab set_joint_effort_target. The IsaacLab
  actuators are IdealPDActuatorCfg with stiffness 0 / damping 0 and effort_limit = the same list, so IsaacLab
  passes the torque through (and clips again, a no-op); effort_limit_sim is IsaacLab's default for explicit
  actuators, so PhysX adds no further clip. PhysX then adds the joint friction / armature from the robot config;
  that friction torque is not observable here. This script wraps _compute_torques of the action term at runtime
  (monkey patch inside this process, no repo change) to record tau_pd and tau.

Pushes (push preset):
  Training pushes (randomization step term apply_pushes -> env._push_robots) are skipped while evaluating. Training
  pushes overwrite the base xy velocity with U(-1, 1) m/s per axis (max_push_vel [1, 1]) every U(5, 10) s, from inside
  _update_tasks_callback (post-physics, before observations), via simulator.robot_root_states +
  set_actor_root_state_tensor_robots and need_to_refresh_envs. This script hooks the same call at the same point
  and applies a push of a fixed magnitude in a uniformly random world direction:
    --push-mode set   base xy velocity := push vector (training semantics; default)
    --push-mode add   base xy velocity += push vector (a pure delta-v of the given magnitude)
  Pushes come every --push-interval-s (4 s) plus a per-env, per-push random delay in [0, gait period) so they hit all
  gait phases (eval mode gives every env the same phase clock). Push RNG is a separate torch.Generator.
  Magnitude-0 groups are the unpushed controls: they get the same (virtual) push times, logged but never applied.

usage (holosoma python: source scripts/source_isaacsim_setup.sh; repo root):
  python validation/results/x2_loco/fast_sac_eval/measure_extended.py --checkpoint <run>/model_0050000.pt \
      --preset cmds|sweep|push [--envs-per-cmd N] [--steps T] [--push-mode set|add] [--push-mags 0,0.5,1,1.5,2]
      [--push-interval-s 4] [--terrain plane|train] [--seed 0] [--out <npz>]
  presets: cmds  = the 7 commands of measure_foot_impact.py, 32 envs each, 1000 steps
           sweep = vx {-1..1 step .25}, vy {-1,-.5,.5,1}, yaw {-1,-.5,.5,1}, combined (.5,.3,.5); 16 envs, 750 steps
           push  = {walk vx 0.5, stand} x magnitudes {0 (control), 0.5, 1, 1.5, 2} m/s; 32 envs, 1000 steps
Output: <out>.npz (+ <out>.json with the run metadata).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

CMDS7 = {  # name: (vx, vy, yaw rate), identical to measure_foot_impact.COMMANDS
    "stand": (0.0, 0.0, 0.0),
    "vx0.3": (0.3, 0.0, 0.0),
    "vx0.6": (0.6, 0.0, 0.0),
    "vx1.0": (1.0, 0.0, 0.0),
    "vx-0.5": (-0.5, 0.0, 0.0),
    "vy0.5": (0.0, 0.5, 0.0),
    "yaw1.0": (0.0, 0.0, 1.0),
}
SWEEP = {}
for _v in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
    SWEEP[f"vx{_v:+.2f}"] = (_v, 0.0, 0.0)
for _v in (-1.0, -0.5, 0.5, 1.0):
    SWEEP[f"vy{_v:+.2f}"] = (0.0, _v, 0.0)
for _v in (-1.0, -0.5, 0.5, 1.0):
    SWEEP[f"yaw{_v:+.2f}"] = (0.0, 0.0, _v)
SWEEP["combo(.5,.3,.5)"] = (0.5, 0.3, 0.5)
PUSH_CMDS = {"walk_vx0.5": (0.5, 0.0, 0.0), "stand": (0.0, 0.0, 0.0)}

PRESETS = {
    "cmds": dict(envs=32, steps=1000),
    "sweep": dict(envs=16, steps=750),
    "push": dict(envs=32, steps=1000),
}


def build_groups(preset, mags):
    """Return (names, cmds[(vx, vy, wz)], push magnitudes) per env group."""
    if preset == "cmds":
        return list(CMDS7), list(CMDS7.values()), [0.0] * len(CMDS7)
    if preset == "sweep":
        return list(SWEEP), list(SWEEP.values()), [0.0] * len(SWEEP)
    names, cmds, pm = [], [], []
    for cn, c in PUSH_CMDS.items():
        for m in mags:
            names.append(f"{cn}_push{m:g}")
            cmds.append(c)
            pm.append(float(m))
    return names, cmds, pm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--preset", choices=tuple(PRESETS), required=True)
    ap.add_argument("--envs-per-cmd", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="control steps (50 Hz)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--terrain", choices=("plane", "train"), default="plane")
    ap.add_argument("--push-mode", choices=("set", "add"), default="set")
    ap.add_argument("--push-mags", default="0,0.5,1.0,1.5,2.0")
    ap.add_argument("--push-interval-s", type=float, default=4.0)
    args, rest = ap.parse_known_args()
    per = args.envs_per_cmd or PRESETS[args.preset]["envs"]
    T = args.steps or PRESETS[args.preset]["steps"]
    mags = [float(x) for x in args.push_mags.split(",")]
    names, cmd_list, push_mag = build_groups(args.preset, mags)

    from holosoma.config_values.terrain import terrain_locomotion_plane
    from holosoma.utils.eval_utils import CheckpointConfig, init_eval_logging, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

    init_eval_logging()
    ckpt = str(Path(args.checkpoint).resolve())
    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=ckpt))
    cfg = saved_cfg.get_eval_config()
    num_envs = per * len(names)
    sim = cfg.simulator.config
    decim = sim.sim.control_decimation
    cfg = dataclasses.replace(
        cfg,
        terrain=terrain_locomotion_plane if args.terrain == "plane" else cfg.terrain,
        simulator=dataclasses.replace(
            cfg.simulator, config=dataclasses.replace(sim, contact_sensor_history_length=decim)
        ),
        training=dataclasses.replace(cfg.training, num_envs=num_envs, headless=True, seed=args.seed),
    )
    if rest:
        print(f"ignoring extra args {rest}", file=sys.stderr)

    env, device, app = setup_simulation_environment(cfg)
    import torch

    scratch = Path("/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/ext_algo_log")
    algo = get_class(cfg.algo._target_)(device=device, env=env, config=cfg.algo.config, log_dir=str(scratch),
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
    E = num_envs
    ndof = env.num_dof
    cmd = torch.tensor([c for c in cmd_list for _ in range(per)], device=device, dtype=torch.float32)
    commands = env.command_manager.commands
    feet = env.feet_indices
    feet_h = env.feet_height_indices
    names_b = list(s.body_names)
    term_idx = env.termination_contact_indices
    knee_idx = torch.tensor([i for i, n in enumerate(names_b) if "knee" in n], device=device, dtype=torch.long)
    print("feet bodies:", [names_b[i] for i in feet.tolist()], "height bodies:", [names_b[i] for i in feet_h.tolist()])
    print("termination bodies:", [names_b[i] for i in term_idx.tolist()], "knee bodies:",
          [names_b[i] for i in knee_idx.tolist()])
    try:
        masses = s._robot.root_physx_view.get_masses().sum(dim=1).cpu().numpy()
    except Exception as e:  # noqa: BLE001
        print("could not read masses:", e, file=sys.stderr)
        masses = np.full(E, np.nan)

    # ---------------- torque hook (runtime wrap of the action term, repo untouched) ----------------
    term = env.action_manager.get_term("joint_control")
    rc = env.robot_config
    assert rc.control.control_type == "P", rc.control.control_type
    assert not term._randomize_torque_rfi, "RFI on: tau_pd would not match"
    tau_pd_buf = torch.zeros(decim, E, ndof, device=device)
    tau_buf = torch.zeros(decim, E, ndof, device=device)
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
        hook["sub"] = k + 1
        return tau

    term._compute_torques = compute_torques_logged

    # ---------------- push hook (same insertion point as the training push) ----------------
    n_push = 0
    if args.preset == "push":
        n_push = int(np.floor((T * env.dt - 1e-9) / args.push_interval_s))
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + args.seed)
    gait = env.command_manager.get_state("locomotion_gait")
    gait_steps = int(round(gait.gait_period / env.dt))
    mag_t = torch.tensor([m for m in push_mag for _ in range(per)], device=device)
    push_mag_np = mag_t.cpu().numpy()
    push_step = np.full((E, max(n_push, 1)), -1, np.int64)
    push_vec = np.zeros((E, max(n_push, 1), 2), np.float32)
    push_pre = np.zeros((E, max(n_push, 1), 3), np.float32)
    push_post = np.zeros((E, max(n_push, 1), 3), np.float32)
    push_phase = np.full((E, max(n_push, 1)), np.nan, np.float32)
    push_alive = np.zeros((E, max(n_push, 1)), np.int64)
    if n_push:
        base = [int(round(args.push_interval_s * (p + 1) / env.dt)) for p in range(n_push)]
        jitter = torch.randint(0, gait_steps, (E, n_push), generator=gen, device=device).cpu().numpy()
        sched = np.array(base)[None, :] + jitter  # (E, P)
        sched[sched >= T] = -1
        theta = torch.rand(E, n_push, generator=gen, device=device) * 2 * np.pi
        vec_all = torch.stack([torch.cos(theta), torch.sin(theta)], -1) * mag_t[:, None, None]  # (E, P, 2)
        push_step[:] = sched
        push_vec[:] = vec_all.cpu().numpy()
    orig_update = env._update_tasks_callback
    pstate = {"t": -1}

    def update_tasks_with_push():
        orig_update()
        t = pstate["t"]
        if not n_push:
            return
        hit = np.argwhere(push_step == t)  # (k, 2): env, push index
        if len(hit) == 0:
            return
        all_ids = torch.as_tensor(hit[:, 0], device=device, dtype=torch.long)
        rs = s.robot_root_states
        pre_all = rs[all_ids, 7:10].clone()
        push_pre[hit[:, 0], hit[:, 1]] = pre_all.cpu().numpy()
        push_post[hit[:, 0], hit[:, 1]] = pre_all.cpu().numpy()  # overwritten below for the real pushes
        push_phase[hit[:, 0], hit[:, 1]] = gait.phase[all_ids, 0].cpu().numpy()
        push_alive[hit[:, 0], hit[:, 1]] = env.episode_length_buf[all_ids].cpu().numpy()
        real = push_mag_np[hit[:, 0]] > 0  # magnitude-0 groups are controls: virtual push time only, no state write
        hit = hit[real]
        if len(hit) == 0:
            return
        ids = torch.as_tensor(hit[:, 0], device=device, dtype=torch.long)
        pidx = hit[:, 1]
        vec = torch.as_tensor(push_vec[hit[:, 0], pidx], device=device)
        env.need_to_refresh_envs[ids] = True
        if args.push_mode == "set":
            rs[ids, 7:9] = vec
        else:
            rs[ids, 7:9] = rs[ids, 7:9] + vec
        s.set_actor_root_state_tensor_robots(ids, rs)
        push_post[hit[:, 0], pidx] = rs[ids, 7:10].cpu().numpy()

    env._update_tasks_callback = update_tasks_with_push

    # ---------------- buffers ----------------
    f32 = np.float32
    buf = dict(
        fxyz=np.zeros((T, decim, E, 2, 3), f32), tau_pd=np.zeros((T, decim, E, ndof), f32),
        tau=np.zeros((T, decim, E, ndof), f32), tau_isaaclab=np.zeros((T, E, ndof), f32),
        q=np.zeros((T, E, ndof), f32), qd=np.zeros((T, E, ndof), f32), action=np.zeros((T, E, ndof), f32),
        action_applied=np.zeros((T, E, ndof), f32), target=np.zeros((T, E, ndof), f32),
        foot_pos=np.zeros((T, E, 2, 3), f32), foot_vel=np.zeros((T, E, 2, 3), f32),
        foot_quat=np.zeros((T, E, 2, 4), f32), foot_angvel=np.zeros((T, E, 2, 3), f32),
        cp_pos=np.zeros((T, E, 2, 3), f32), cp_vel=np.zeros((T, E, 2, 3), f32), root=np.zeros((T, E, 13), f32),
        dones=np.zeros((T, E), bool), time_outs=np.zeros((T, E), bool), cmd=np.zeros((T, E, 3), f32),
        phase=np.zeros((T, E, 2), f32), term_contact_max=np.zeros((T, E), f32),
        knee_contact_max=np.zeros((T, E), f32),
    )
    dof_ids = s.dof_ids
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            commands[:, :3] = cmd
            a = policy({"actor_obs": torch.cat([obs[k] for k in actor_obs_keys], dim=1)})
            hook["sub"] = 0
            pstate["t"] = t
            # state used by the PD loop this step is taken after process_actions (inside env.step); record the
            # applied action right after the step from the action term buffers (unchanged until the next step)
            obs, _, done, extras = env.step({"actions": a})
            assert hook["sub"] == decim, hook["sub"]
            buf["action"][t] = a.cpu().numpy()
            aa = term._actions_after_delay
            buf["action_applied"][t] = aa.cpu().numpy()
            buf["target"][t] = (aa * term.action_scales + env.default_dof_pos).cpu().numpy()
            buf["tau_pd"][t] = tau_pd_buf.cpu().numpy()
            buf["tau"][t] = tau_buf.cpu().numpy()
            buf["tau_isaaclab"][t] = s._robot.data.applied_torque[:, dof_ids].cpu().numpy()
            h = s.contact_forces_history[:, :decim][:, :, feet].flip(1)  # oldest physics step first
            buf["fxyz"][t] = h.permute(1, 0, 2, 3).cpu().numpy()
            buf["q"][t] = s.dof_pos.cpu().numpy()
            buf["qd"][t] = s.dof_vel.cpu().numpy()
            buf["foot_pos"][t] = s._rigid_body_pos[:, feet].cpu().numpy()
            buf["foot_vel"][t] = s._rigid_body_vel[:, feet].cpu().numpy()
            buf["foot_quat"][t] = s._rigid_body_rot[:, feet].cpu().numpy()
            buf["foot_angvel"][t] = s._rigid_body_ang_vel[:, feet].cpu().numpy()
            buf["cp_pos"][t] = s._rigid_body_pos[:, feet_h].cpu().numpy()
            buf["cp_vel"][t] = s._rigid_body_vel[:, feet_h].cpu().numpy()
            buf["root"][t] = s.robot_root_states[:].cpu().numpy()
            buf["dones"][t] = done.bool().cpu().numpy()
            to = extras.get("time_outs")
            if isinstance(to, torch.Tensor):
                buf["time_outs"][t] = to.bool().cpu().numpy()
            buf["cmd"][t] = commands[:, :3].cpu().numpy()
            buf["phase"][t] = gait.phase.cpu().numpy()
            cf = s.contact_forces
            buf["term_contact_max"][t] = cf[:, term_idx].norm(dim=-1).amax(1).cpu().numpy()
            if knee_idx.numel():
                buf["knee_contact_max"][t] = cf[:, knee_idx].norm(dim=-1).amax(1).cpu().numpy()
            if t % 100 == 0:
                print(f"step {t}/{T}, envs with a done so far {int(buf['dones'][: t + 1].any(0).sum())}, "
                      f"{time.time() - t0:.0f}s", flush=True)

    out = Path(args.out) if args.out else HERE / f"{Path(ckpt).stem}_{args.preset}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    lo = np.array(rc.dof_pos_lower_limit_list, f32)
    hi = np.array(rc.dof_pos_upper_limit_list, f32)
    act_scale_actor = None
    actor = getattr(algo, "actor", None)
    if actor is not None and hasattr(actor, "action_scale"):
        act_scale_actor = actor.action_scale.detach().cpu().numpy()
    delay = getattr(env, "action_delay_idx", None)
    np.savez_compressed(
        out, **buf, masses=masses, cmd_names=np.array(names), envs_per_cmd=per, group_cmd=np.array(cmd_list, f32),
        group_push_mag=np.array(push_mag, f32), physics_dt=1.0 / sim.sim.fps, control_dt=decim / sim.sim.fps,
        dof_names=np.array(list(env.dof_names)), effort_limit=env.torque_limits.cpu().numpy(),
        pos_limit_hard=np.stack([lo, hi], 1), pos_limit_soft=env.dof_pos_limits.cpu().numpy(),
        default_dof_pos=env.default_dof_pos[0].cpu().numpy(), p_gains=term.p_gains.cpu().numpy(),
        d_gains=term.d_gains.cpu().numpy(), action_scales=term.action_scales.cpu().numpy(),
        actor_action_scale=act_scale_actor if act_scale_actor is not None else np.full(ndof, np.nan, f32),
        kp_scale=term._kp_scale.cpu().numpy(), kd_scale=term._kd_scale.cpu().numpy(),
        action_delay=delay.cpu().numpy() if isinstance(delay, torch.Tensor) else np.full(E, -1),
        push_step=push_step, push_vec=push_vec, push_pre_vel=push_pre, push_post_vel=push_post,
        push_phase=push_phase, push_alive_steps=push_alive, push_mode=args.push_mode,
        push_interval_s=args.push_interval_s, gait_steps=gait_steps,
    )
    meta = dict(checkpoint=ckpt, algo=cfg.algo._target_, preset=args.preset, terrain=args.terrain, num_envs=E,
                envs_per_cmd=per, steps=T, groups=dict(zip(names, cmd_list)), push_mag=dict(zip(names, push_mag)),
                push_mode=args.push_mode if n_push else None, push_interval_s=args.push_interval_s if n_push else None,
                n_push_per_env=n_push, seed=args.seed, gravity=9.81, mass_mean=float(np.nanmean(masses)),
                mass_min=float(np.nanmin(masses)), mass_max=float(np.nanmax(masses)),
                wall_s=round(time.time() - t0, 1))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("saved", out, meta)
    if app:
        close_simulation_app(app, env=env)


if __name__ == "__main__":
    main()
