#!/usr/bin/env python3
"""Do the X2 loco feet stomp? Roll out a PPO or FastSAC checkpoint at fixed velocity commands and log the foot contact forces
at every physics step (200 Hz), plus the foot / base states at every control step (50 Hz).

Setup (on top of the run's own eval config, i.e. saved holosoma_config.yaml + eval_overrides):
  * flat plane (terrain_locomotion_plane) instead of the training mix, so impacts are not mixed with terrain bumps
    (--terrain train keeps the run's own terrain mix, for a robustness check)
  * contact_sensor_history_length = control_decimation (4), so all 4 physics steps of each control step are read
    (the run's config keeps only the 3 latest)
  * headless, pushes off (pushes are already off while evaluating), startup randomization (mass, CoM, friction,
    kp/kd) kept as in training; the per-env total mass is saved so forces can be expressed in body weights
  * commands are overwritten before every control step; one block of envs per command

usage (holosoma python, repo root):
  python validation/results/x2_loco/foot_impact/measure_foot_impact.py \
      --checkpoint logs/hv-x2-manager/<run>/model_02200.pt [--envs-per-cmd 32] [--steps 1000] [--out <npz>]
      [--terrain plane|train]
The algo class comes from the saved config, so PPO and FastSAC checkpoints both work (FastSAC acts with its
deterministic tanh mean). The FastSAC offline dataset writer is only opened by learn(), so this never touches it.
Output: <out>.npz with fz/fxyz per physics step, foot/base states per control step, commands, dones, masses.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

COMMANDS = {  # name: (vx, vy, yaw rate)
    "stand": (0.0, 0.0, 0.0),
    "vx0.3": (0.3, 0.0, 0.0),
    "vx0.6": (0.6, 0.0, 0.0),
    "vx1.0": (1.0, 0.0, 0.0),
    "vx-0.5": (-0.5, 0.0, 0.0),
    "vy0.5": (0.0, 0.5, 0.0),
    "yaw1.0": (0.0, 0.0, 1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--envs-per-cmd", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000, help="control steps (50 Hz)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--terrain", choices=("plane", "train"), default="plane")
    args, rest = ap.parse_known_args()

    from holosoma.config_values.terrain import terrain_locomotion_plane
    from holosoma.utils.eval_utils import CheckpointConfig, init_eval_logging, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment

    init_eval_logging()
    ckpt = str(Path(args.checkpoint).resolve())
    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=ckpt))
    cfg = saved_cfg.get_eval_config()
    names = list(COMMANDS)
    num_envs = args.envs_per_cmd * len(names)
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

    algo = get_class(cfg.algo._target_)(
        device=device, env=env, config=cfg.algo.config, log_dir="/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/foot_impact_algo_log", multi_gpu_cfg=None
    )
    algo.setup()
    algo.load(ckpt)
    if hasattr(algo, "_eval_mode"):
        algo._eval_mode()
    actor_obs_keys = list(getattr(algo, "actor_obs_keys", None) or algo.config.actor_obs_keys)
    env.set_is_evaluating()
    policy = algo.get_inference_policy()
    obs = env.reset_all()

    cmd = torch.tensor([COMMANDS[n] for n in names for _ in range(args.envs_per_cmd)], device=device)
    commands = env.command_manager.commands
    s = env.simulator
    feet = env.feet_indices
    feet_h = env.feet_height_indices
    names_b = s.body_names if hasattr(s, "body_names") else env.body_names
    print("feet bodies:", [names_b[i] for i in feet.tolist()], "height bodies:", [names_b[i] for i in feet_h.tolist()])
    try:
        masses = s._robot.root_physx_view.get_masses().sum(dim=1).cpu().numpy()
    except Exception as e:  # noqa: BLE001
        print("could not read masses:", e, file=sys.stderr)
        masses = np.full(num_envs, np.nan)

    T, E = args.steps, num_envs
    fxyz = np.zeros((T, decim, E, 2, 3), np.float32)
    foot_pos = np.zeros((T, E, 2, 3), np.float32)
    foot_vel = np.zeros((T, E, 2, 3), np.float32)
    cp_pos = np.zeros((T, E, 2, 3), np.float32)
    cp_vel = np.zeros((T, E, 2, 3), np.float32)
    root = np.zeros((T, E, 13), np.float32)
    dones = np.zeros((T, E), bool)
    cmd_log = np.zeros((T, E, 3), np.float32)
    phase = np.zeros((T, E, 2), np.float32)
    gait = env.command_manager.get_state("locomotion_gait")
    with torch.no_grad():
        for t in range(T):
            commands[:, :3] = cmd
            a = policy({"actor_obs": torch.cat([obs[k] for k in actor_obs_keys], dim=1)})
            obs, _, done, _ = env.step({"actions": a})
            h = s.contact_forces_history[:, :decim][:, :, feet].flip(1)  # chronological: oldest physics step first
            fxyz[t] = h.permute(1, 0, 2, 3).cpu().numpy()
            foot_pos[t] = s._rigid_body_pos[:, feet].cpu().numpy()
            foot_vel[t] = s._rigid_body_vel[:, feet].cpu().numpy()
            cp_pos[t] = s._rigid_body_pos[:, feet_h].cpu().numpy()
            cp_vel[t] = s._rigid_body_vel[:, feet_h].cpu().numpy()
            root[t] = s.robot_root_states[:].cpu().numpy()
            dones[t] = done.bool().cpu().numpy()
            cmd_log[t] = commands[:, :3].cpu().numpy()
            phase[t] = gait.phase.cpu().numpy()
            if t % 100 == 0:
                print(f"step {t}/{T}, falls so far {int(dones[: t + 1].any(0).sum())}", flush=True)

    out = Path(args.out) if args.out else Path(__file__).resolve().parent / (Path(ckpt).stem + "_foot_impact.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, fxyz=fxyz, foot_pos=foot_pos, foot_vel=foot_vel, cp_pos=cp_pos, cp_vel=cp_vel, root=root, dones=dones,
        cmd=cmd_log, phase=phase, masses=masses, cmd_names=np.array(names), envs_per_cmd=args.envs_per_cmd,
        physics_dt=1.0 / sim.sim.fps, control_dt=decim / sim.sim.fps,
    )
    meta = dict(checkpoint=ckpt, algo=cfg.algo._target_, terrain=args.terrain, num_envs=E, steps=T, commands=COMMANDS, gravity=9.81,
                mass_mean=float(np.nanmean(masses)), mass_min=float(np.nanmin(masses)), mass_max=float(np.nanmax(masses)))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("saved", out, meta)
    if app:
        close_simulation_app(app, env=env)


if __name__ == "__main__":
    main()
