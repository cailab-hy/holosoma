#!/usr/bin/env python3
"""Render phone-friendly videos of an X2 loco walking policy (PPO or FastSAC) with holosoma's own IsaacSim recorder.

Rollout setup (same as validation/results/x2_loco/foot_impact/measure_foot_impact.py):
  * the run's saved config (holosoma_config.yaml next to the checkpoint) -> its eval config; the algo class comes
    from the saved config, so PPO and FastSAC both work (FastSAC acts with its deterministic tanh mean)
  * flat plane (terrain_locomotion_plane) by default; --terrain train keeps the run's terrain mix (flat / low
    obstacles / rough tiles, 8 m x 8 m each, types drawn at random per tile). Eval puts every robot on tile (0, 0),
    whatever its type, so env 0 is moved to a rough tile whose +x neighbour (where the forward segments end up) is
    rough too (--tile ROW COL to pick one by hand). The terrain mesh is drawn black by the simulator; for the video it
    gets a grey visual material (--terrain-color), which changes only how it looks, not its collision or friction.
  * headless, pushes off (pushes are skipped while evaluating), startup randomization (mass, CoM, friction, kp/kd)
    kept as in training; no timeout (eval max_episode_length_s = 1e5)
  * --num-envs envs (default 1), env 0 is recorded; the command is overwritten before every 50 Hz control step
  * no robot / config / source file is changed; only this process's in-memory config is edited

Command schedule (vx m/s, vy m/s, yaw rate rad/s), 42 s in total:
    stand 3 s | vx 0.3 4 s | vx 0.6 4 s | vx 1.0 5 s | stand 3 s | vx -0.5 4 s |
    vy +0.5 4 s | vy -0.5 4 s | yaw +1.0 4 s | yaw -1.0 4 s | stand 3 s

Frames come from holosoma's IsaacSimVideoRecorder (logger.video = VideoConfig: replicator camera, cartesian tracking
camera, the recorder's own command overlay "vx=.., vy=.., ang_vel=.." drawn from simulator.commands). The recorder's
episode-based encoder (300 kbit/s cap, timestamp file names) is bypassed: each captured frame is handed to this script,
which adds overlay lines in the same style (sim time, segment, base velocity of env 0 in its heading frame, trailing
1 s mean) and pipes it to ffmpeg (libx264, yuv420p, +faststart, so it plays on phones). The physics is deterministic
for a given seed: the overview and feet runs with --seed 0 gave bit-identical base/foot trajectories, so the two views
show the same rollout.

Views (--view):
  overview  front-left tracking camera (world-frame offset, the robot starts facing +x), real time: one frame per
            control step written at 50 fps; the whole schedule.
  feet      low side camera on the robot's right (camera height fixed above the ground, tracks the base in x/y)
            looking at the feet; only the vx 0.6 / vx 1.0 window, sim t = 7..15 s. Frames are captured at every
            physics step (200 Hz; render_interval = 1 in this process) and written at 50 fps = 4x slow.
            --feet-capture control captures once per control step instead (50 Hz, each frame written twice at
            25 fps = 12.5 distinct frames/s, also 4x slow).

usage (repo root, after `source scripts/source_isaacsim_setup.sh`):
  python validation/results/x2_loco/fast_sac_eval/render_loco_video.py \
      --checkpoint logs/hv-x2-manager/<run>/model_0050000.pt --view overview|feet \
      [--terrain plane|train] [--tile ROW COL] [--terrain-color R G B] [--width 1280 --height 720] [--out <mp4>]
      [--seed 0] [--num-envs 1]

Outputs: <out>.mp4, <out>.json (segment timetable in sim time and video time, per-segment measured velocities of env 0,
falls, frame stats) and <out>.npz (env-0 time series per control step: command, root state, foot heights, done).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCHEDULE = [  # (label, seconds, vx, vy, yaw rate)
    ("stand", 3.0, 0.0, 0.0, 0.0),
    ("forward 0.3", 4.0, 0.3, 0.0, 0.0),
    ("forward 0.6", 4.0, 0.6, 0.0, 0.0),
    ("forward 1.0", 5.0, 1.0, 0.0, 0.0),
    ("stand", 3.0, 0.0, 0.0, 0.0),
    ("backward 0.5", 4.0, -0.5, 0.0, 0.0),
    ("sidestep left 0.5", 4.0, 0.0, 0.5, 0.0),
    ("sidestep right 0.5", 4.0, 0.0, -0.5, 0.0),
    ("turn left 1.0", 4.0, 0.0, 0.0, 1.0),
    ("turn right 1.0", 4.0, 0.0, 0.0, -1.0),
    ("stand", 3.0, 0.0, 0.0, 0.0),
]
FEET_WINDOW = (7.0, 15.0)  # sim seconds: the whole vx 0.6 segment and the first 4 s of vx 1.0
SLOW = 4
OUT_FPS = 50
WARMUP_RENDERS = 8  # renders without physics after the camera is placed, so the first frame is not black


def tile_heights(terrain, r: int, c: int) -> np.ndarray:
    """Heights (m) of terrain tile (row r, col c) from holosoma's Terrain height field."""
    L, W, b = terrain._length_per_env_pixels, terrain._width_per_env_pixels, terrain._border
    return terrain._height_field_raw[b + r * L : b + (r + 1) * L, b + c * W : b + (c + 1) * W] * terrain._vertical_scale


def describe_tile(terrain, r: int, c: int) -> dict:
    """Tile type guess: flat = all 0, rough = all below 0 (random -2.5..-8 cm field), else low obstacles (holes)."""
    if not (0 <= r < terrain._num_rows and 0 <= c < terrain._num_cols):
        return dict(type="outside grid (border)")
    h = tile_heights(terrain, r, c)
    kind = "flat" if not h.any() else ("rough" if (h < 0).all() else "low obstacles")
    return dict(type=kind, min_cm=round(float(h.min()) * 100, 1), std_cm=round(float(h.std()) * 100, 2))


def pick_rough_tile(terrain) -> tuple[int, int]:
    """Roughest tile (by height std) that is rough and whose +x neighbour is rough too."""
    best, best_score = (0, 0), -1.0
    for r in range(terrain._num_rows - 1):
        for c in range(terrain._num_cols):
            a, b = describe_tile(terrain, r, c), describe_tile(terrain, r + 1, c)
            if a["type"] == b["type"] == "rough" and min(a["std_cm"], b["std_cm"]) > best_score:
                best, best_score = (r, c), min(a["std_cm"], b["std_cm"])
    return best


def yaw_from_xyzw(q: np.ndarray) -> float:
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class FfmpegWriter:
    """Pipe RGB frames into ffmpeg -> H.264 / yuv420p mp4 with the moov atom up front."""

    def __init__(self, path: Path, width: int, height: int, fps: float, crf: int = 20) -> None:
        exe = shutil.which("ffmpeg")
        if exe is None:
            import imageio_ffmpeg  # bundled with the hssim env

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.path, self.size, self.count = path, (height, width), 0
        cmd = [
            exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", str(path),
        ]  # fmt: skip
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray, repeat: int = 1) -> None:
        if frame.shape[:2] != self.size:
            import cv2

            frame = cv2.resize(frame, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        buf = np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8).tobytes()
        for _ in range(repeat):
            self.proc.stdin.write(buf)
            self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--view", choices=("overview", "feet"), default="overview")
    ap.add_argument("--terrain", choices=("plane", "train"), default="plane")
    ap.add_argument("--tile", type=int, nargs=2, default=None, metavar=("ROW", "COL"),
                    help="--terrain train only: spawn env 0 on this tile (default: auto, a rough tile with a rough +x "
                    "neighbour)")
    ap.add_argument("--terrain-color", type=float, nargs=3, default=(0.25, 0.26, 0.29), metavar=("R", "G", "B"),
                    help="--terrain train only: diffuse color of the terrain's visual material")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feet-capture", choices=("physics", "control"), default="physics")
    ap.add_argument("--out", default=None, help="output .mp4 (default: videos/<ckpt>_<view>_<terrain>.mp4)")
    ap.add_argument("--algo-log-dir", default=None, help="scratch log dir for the algo object (default: a temp dir)")
    args, rest = ap.parse_known_args()
    if rest:
        print(f"ignoring extra args {rest}", file=sys.stderr)

    from holosoma.config_types.video import CartesianCameraConfig, VideoConfig
    from holosoma.config_values.terrain import terrain_locomotion_plane
    from holosoma.utils.eval_utils import CheckpointConfig, init_eval_logging, load_saved_experiment_config
    from holosoma.utils.helpers import get_class
    from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment
    from holosoma.utils.video_utils import overlay_text_on_image

    init_eval_logging()
    ckpt = str(Path(args.checkpoint).resolve())
    out = Path(args.out) if args.out else HERE / "videos" / f"{Path(ckpt).stem}_{args.view}_{args.terrain}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    saved_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=ckpt))
    cfg = saved_cfg.get_eval_config()
    sim = cfg.simulator.config
    decim = sim.sim.control_decimation
    physics_capture = args.view == "feet" and args.feet_capture == "physics"

    if args.view == "overview":
        # front-left of a robot facing +x, a little above the pelvis (pelvis ~0.65 m), looking at the mid body
        camera = CartesianCameraConfig(offset=[2.3, 1.5, 0.25], target_offset=[0.0, 0.0, -0.05], smoothing=0.95)
        vfov = 45.0
    else:
        # right side of a robot facing +x; z values are heights above the ground (z of the tracked point is pinned)
        camera = CartesianCameraConfig(
            offset=[0.0, -0.85, 0.10], target_offset=[0.0, 0.0, 0.17], smoothing=0.97 if physics_capture else 0.9
        )
        vfov = 40.0
    video_cfg = VideoConfig(
        enabled=True, interval=10**9, width=args.width, height=args.height, upload_to_wandb=False,
        show_command_overlay=True, record_env_id=0, camera=camera, vertical_fov=vfov, use_recording_thread=False,
        save_dir=str(out.parent),
    )  # fmt: skip
    cfg = dataclasses.replace(
        cfg,
        terrain=terrain_locomotion_plane if args.terrain == "plane" else cfg.terrain,
        simulator=dataclasses.replace(
            cfg.simulator,
            config=dataclasses.replace(
                sim, sim=dataclasses.replace(sim.sim, render_interval=1 if physics_capture else sim.sim.render_interval)
            ),
        ),
        training=dataclasses.replace(cfg.training, num_envs=args.num_envs, headless=True, seed=args.seed),
        logger=dataclasses.replace(cfg.logger, video=video_cfg),
    )

    env, device, app = setup_simulation_environment(cfg)
    import torch

    algo = get_class(cfg.algo._target_)(
        device=device, env=env, config=cfg.algo.config,
        log_dir=args.algo_log_dir or tempfile.mkdtemp(prefix="render_loco_video_"), multi_gpu_cfg=None,
    )  # fmt: skip
    algo.setup()
    algo.load(ckpt)
    if hasattr(algo, "_eval_mode"):
        algo._eval_mode()
    actor_obs_keys = list(getattr(algo, "actor_obs_keys", None) or algo.config.actor_obs_keys)
    env.set_is_evaluating()
    policy = algo.get_inference_policy()

    s = env.simulator
    rec = s.video_recorder
    assert rec is not None, "video recorder was not created (logger.video.enabled)"

    terrain_state = env.terrain_manager.get_state("locomotion_terrain")
    tile_info = None
    if args.terrain == "train":
        terrain = terrain_state.terrain
        r, c = args.tile if args.tile is not None else pick_rough_tile(terrain)
        origin = torch.as_tensor(terrain._env_origins[r, c], device=device, dtype=torch.float)
        terrain_state._env_origins[0] = origin
        tile_info = dict(tile=[int(r), int(c)], origin=origin.tolist(),
                         start_tile=describe_tile(terrain, r, c), next_tile_x=describe_tile(terrain, r + 1, c))  # fmt: skip
        print(f"env 0 moved to terrain tile {tile_info}")
        import isaaclab.sim as sim_utils

        look = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(args.terrain_color), roughness=0.8)
        look.func("/World/ground/renderVideoMaterial", look)
        sim_utils.bind_visual_material("/World/ground/mesh", "/World/ground/renderVideoMaterial")

    # Recording is driven by this script, not by episodes: a fall/reset of env 0 must not stop or encode the video.
    rec.on_episode_start = lambda env_id=0: None
    rec.on_episode_end = lambda env_id=0: None
    pending: list[np.ndarray] = []
    rec._add_frame = lambda frame: pending.append(np.array(frame[:, :, :3], dtype=np.uint8, copy=True))
    if physics_capture:

        def capture_every_physics_step(env_id: int = 0) -> None:
            if rec.is_recording and env_id == rec.config.record_env_id:
                rec._capture_frame_impl()

        rec.capture_frame = capture_every_physics_step
    if args.view == "feet":
        orig_params = rec._get_camera_parameters
        ground_z = float(terrain_state.env_origins[0, 2]) if args.terrain == "train" else 0.0

        def camera_at_ground(robot_pos=None):
            p = s.robot_root_states[0, :3]
            return orig_params(robot_pos=(float(p[0]), float(p[1]), ground_z))

        rec._get_camera_parameters = camera_at_ground

    obs = env.reset_all()
    feet = env.feet_indices
    feet_h = env.feet_height_indices
    try:
        mass0 = float(s._robot.root_physx_view.get_masses().sum(dim=1)[0])
    except Exception as e:  # noqa: BLE001
        print("could not read mass:", e, file=sys.stderr)
        mass0 = float("nan")

    dt = decim / sim.sim.fps  # control step, 0.02 s
    seg_steps = [round(sec / dt) for _, sec, *_ in SCHEDULE]
    seg_start = np.concatenate([[0], np.cumsum(seg_steps)]).astype(int)
    total_steps = int(seg_start[-1])
    if args.view == "feet":
        k_begin, k_end = round(FEET_WINDOW[0] / dt), round(FEET_WINDOW[1] / dt)
    else:
        k_begin, k_end = 0, total_steps
    if physics_capture:
        writer_fps, repeat, frame_dt = OUT_FPS, 1, dt / decim
    elif args.view == "feet":
        writer_fps, repeat, frame_dt = 25, 2, dt
    else:
        writer_fps, repeat, frame_dt = OUT_FPS, 1, dt
    slow = 1 if args.view == "overview" else SLOW
    writer = FfmpegWriter(out, args.width, args.height, writer_fps)

    def start_recording() -> None:
        rec.start_recording(episode_id=0)
        rec._update_camera_position()
        for _ in range(WARMUP_RENDERS):
            s.render()
            rec._update_camera_position()

    n_log = total_steps
    log = {
        "cmd": np.zeros((n_log, 3), np.float32), "root": np.zeros((n_log, 13), np.float32),
        "vel_heading": np.zeros((n_log, 3), np.float32), "yaw": np.zeros(n_log, np.float32),
        "foot_z": np.zeros((n_log, 2), np.float32), "cp_z": np.zeros((n_log, 2), np.float32),
        "done": np.zeros(n_log, bool), "frames": np.zeros(n_log, np.int16),
    }  # fmt: skip
    vel_hist: deque = deque(maxlen=round(1.0 / dt))
    falls: list[float] = []
    black_frames = 0
    commands = env.command_manager.commands
    t_wall = time.time()
    k_stop = k_end if args.view == "feet" else total_steps
    with torch.no_grad():
        for k in range(k_stop):
            seg = int(np.searchsorted(seg_start, k, side="right") - 1)
            label, _, vx, vy, wz = SCHEDULE[seg]
            if k == k_begin:
                start_recording()
            commands[:, :3] = torch.tensor([vx, vy, wz], device=device)
            a = policy({"actor_obs": torch.cat([obs[n] for n in actor_obs_keys], dim=1)})
            obs, _, done, _ = env.step({"actions": a})

            root = s.robot_root_states[0].detach().cpu().numpy()
            yaw = yaw_from_xyzw(root[3:7])
            c, sn = math.cos(yaw), math.sin(yaw)
            vh = np.array([c * root[7] + sn * root[8], -sn * root[7] + c * root[8], root[12]], np.float32)
            vel_hist.append(vh)
            log["cmd"][k] = (vx, vy, wz)
            log["root"][k] = root
            log["vel_heading"][k] = vh
            log["yaw"][k] = yaw
            log["foot_z"][k] = s._rigid_body_pos[0, feet, 2].cpu().numpy()
            log["cp_z"][k] = s._rigid_body_pos[0, feet_h, 2].cpu().numpy()
            log["done"][k] = bool(done[0])
            log["frames"][k] = len(pending)
            if bool(done[0]):
                falls.append(round((k + 1) * dt, 3))
                vel_hist.clear()
                print(f"env 0 done (fell / reset) at t={(k + 1) * dt:.2f}s", flush=True)

            if k >= k_begin and pending:
                avg = np.mean(vel_hist, axis=0) if vel_hist else np.zeros(3)
                n = len(pending)
                for j, frame in enumerate(pending):
                    t_frame = k * dt + (j + 1) * (dt / n)
                    if frame.max() == 0:
                        black_frames += 1
                    if args.view == "feet":
                        lines = [f"t = {t_frame:6.3f} s   {label} ({seg + 1}/{len(SCHEDULE)})"]
                    else:
                        lines = [f"t = {t_frame:5.2f} s   {label} ({seg + 1}/{len(SCHEDULE)})"]
                    lines.append(f"base vel, 1 s avg:  vx {avg[0]:+.2f}  vy {avg[1]:+.2f}  yaw {avg[2]:+.2f}")
                    if falls and t_frame - falls[-1] < 3.0:
                        lines.append(f"FELL at t = {falls[-1]:.2f} s (env reset)")
                    img = frame
                    for i, line in enumerate(lines):
                        img = overlay_text_on_image(img, line, position=(50, 50 + 34 * (i + 1)), font_scale=0.8)
                    if args.view == "feet":
                        img = overlay_text_on_image(
                            img, f"{SLOW}x slow", position=(args.width - 230, 60), font_scale=1.4,
                            color=(255, 220, 0), thickness=3,
                        )  # fmt: skip
                    writer.write(img, repeat=repeat)
            pending.clear()
            if k % 250 == 0:
                print(f"step {k}/{k_stop} t={k * dt:.1f}s seg={label} frames={writer.count} "
                      f"wall={time.time() - t_wall:.0f}s", flush=True)  # fmt: skip
    rec.stop_recording()
    writer.close()
    wall = time.time() - t_wall

    segments = []
    for i, (label, sec, vx, vy, wz) in enumerate(SCHEDULE):
        a_, b_ = int(seg_start[i]), int(seg_start[i + 1])
        lo, hi = max(a_, k_begin), min(b_, k_stop)
        if lo >= hi:
            continue
        half = (a_ + b_) // 2
        v_ss = log["vel_heading"][max(half, lo):hi]
        root = log["root"]
        segments.append(dict(
            label=label, command=[vx, vy, wz], sim_t=[round(a_ * dt, 3), round(b_ * dt, 3)],
            video_t=[round((lo - k_begin) * dt * slow, 3), round((hi - k_begin) * dt * slow, 3)],
            vel_heading_second_half_mean=[round(float(v), 3) for v in v_ss.mean(0)] if len(v_ss) else None,
            displacement_world_xy=[round(float(v), 3) for v in (root[hi - 1, :2] - root[lo, :2])],
            yaw_change_deg=round(math.degrees(float(np.unwrap(log["yaw"][lo:hi])[-1] - log["yaw"][lo])), 1),
            falls=int(log["done"][lo:hi].sum()),
        ))  # fmt: skip
    meta = dict(
        checkpoint=ckpt, algo=cfg.algo._target_, view=args.view, terrain=args.terrain, tile=tile_info,
        num_envs=args.num_envs, seed=args.seed, env0_total_mass_kg=mass0, width=args.width, height=args.height,
        writer_fps=writer_fps, frames_written=writer.count, video_duration_s=round(writer.count / writer_fps, 3),
        slow_factor=slow, capture="physics 200 Hz" if physics_capture else "control 50 Hz",
        repeat_each_frame=repeat, black_frames=black_frames, falls_t=falls,
        frames_per_control_step=sorted({int(v) for v in log["frames"][k_begin:k_stop]}),
        camera=dataclasses.asdict(camera), vertical_fov=vfov, sim_window_s=[k_begin * dt, k_stop * dt],
        wall_time_s=round(wall, 1), segments=segments, schedule=SCHEDULE,
    )  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(out.with_suffix(".npz"), dt=dt, **{k_: v[:k_stop] for k_, v in log.items()})
    print("saved", out, json.dumps({k_: meta[k_] for k_ in ("frames_written", "video_duration_s", "falls_t",
                                                            "black_frames", "frames_per_control_step")}))  # fmt: skip
    if app:
        close_simulation_app(app, env=env)


if __name__ == "__main__":
    main()
