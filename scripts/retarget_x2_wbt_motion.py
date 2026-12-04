#!/usr/bin/env python3
"""Retarget a human clip to the AgiBot X2 Ultra with self-collision constraints.

Wrapper around ``holosoma_retargeting/examples/robot_retarget.py`` (``--robot x2``) that adds
the self-collision pairs used for the shipped X2 whole-body-tracking motions (forearms vs
legs / pelvis / torso, forearm vs forearm, leg vs leg) and, for LAFAN, the options the G1
motions use (``foot_sticking_tolerance=0.02``, ``ground_range=+-10``).

Run with the retargeting environment (``source scripts/source_retargeting_setup.sh``):

    # OMOMO (smplh)
    python scripts/retarget_x2_wbt_motion.py --data-path demo_data/OMOMO_new \
        --task-name sub3_largebox_003 --data-format smplh --save-dir /tmp/x2/omomo

    # LAFAN, only frames 5000..5241 (+-40 frames of margin) of a long clip
    python scripts/retarget_x2_wbt_motion.py --data-path demo_data/lafan \
        --task-name fight1_subject3 --data-format lafan --save-dir /tmp/x2/lafan \
        --lafan-window 5000 5241

Relative paths are resolved against the retargeting package directory. The result
(``<save-dir>/<task-name>.npz``, 30 Hz ``qpos``) is converted to a tracking motion with
``data_conversion/convert_data_format_mj.py --robot x2`` (the script prints the command).

``--lafan-window`` retargets ``[START - margin, END + margin]`` instead of the whole clip
(about 1 frame/s with self-collision constraints). ``robot_retarget.py`` puts the ground at
the lowest toe height of the sequence it is given, so one frame carrying the full-clip toe
minimum is appended to the window: the ground height is then the same as when retargeting
the full clip. The appended frame lies outside the printed ``--line-range``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

import holosoma_retargeting
import numpy as np
from holosoma_retargeting.config_types.data_type import DEMO_JOINTS_REGISTRY, MotionDataConfig
from holosoma_retargeting.config_types.retargeter import RetargeterConfig, SelfCollisionConfig
from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.config_types.robot import RobotConfig
from holosoma_retargeting.config_types.task import TaskConfig

PACKAGE_DIR = Path(holosoma_retargeting.__file__).resolve().parent


def x2_self_collision_pairs() -> list[tuple[str, str]]:
    """Body pairs kept apart while retargeting (bodies that carry collision geoms)."""
    sides = ("left", "right")
    arm = [f"{side}_{body}" for side in sides for body in ("elbow_link", "wrist_pitch_link", "wrist_roll_link")]
    leg = [f"{side}_{body}" for side in sides for body in ("hip_roll_link", "hip_yaw_link", "knee_link")]
    pairs = [(a, b) for a in arm for b in [*leg, "pelvis", "torso_link"]]
    pairs += [(a, b) for a in arm[:3] for b in arm[3:]]
    cross = ("hip_yaw_link", "knee_link", "ankle_roll_link")
    pairs += [(f"left_{a}", f"right_{b}") for a in cross for b in cross]
    return pairs


def write_lafan_window(src: Path, dst: Path, start: int, end: int, margin: int) -> tuple[int, int]:
    """Write frames [start - margin, end + margin] of a raw LAFAN clip plus one ground-anchor frame.

    Returns the (first, last) index of [start, end] inside the written window.
    """
    clip = np.load(src)
    joints = DEMO_JOINTS_REGISTRY["lafan"]
    toes = [joints.index("LeftToeBase"), joints.index("RightToeBase")]
    lo, hi = start - margin, end + margin
    if lo < 0 or hi >= len(clip):
        raise ValueError(f"window [{lo}, {hi}] is outside the clip (0..{len(clip) - 1})")
    window = clip[lo : hi + 1].copy()
    # raw LAFAN is y-up: lower a copy of the last frame until its toes reach the full-clip minimum
    anchor = window[-1:].copy()
    anchor[:, :, 1] -= anchor[0, toes, 1].min() - clip[:, toes, 1].min()
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, np.concatenate([window, anchor], axis=0))
    return margin, margin + (end - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, required=True, help="directory holding the human clip")
    parser.add_argument("--task-name", required=True, help="clip name without extension")
    parser.add_argument("--data-format", choices=("lafan", "smplh"), required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--self-collision-tolerance", type=float, default=0.005, help="minimum distance [m]")
    parser.add_argument("--no-self-collision", action="store_true")
    parser.add_argument("--lafan-window", type=int, nargs=2, metavar=("START", "END"), help="inclusive frames")
    parser.add_argument("--margin", type=int, default=40, help="extra frames on each side of --lafan-window")
    args = parser.parse_args()

    data_path = args.data_path if args.data_path.is_absolute() else PACKAGE_DIR / args.data_path
    save_dir = args.save_dir if args.save_dir.is_absolute() else PACKAGE_DIR / args.save_dir
    line_range = None
    if args.lafan_window is not None:
        if args.data_format != "lafan":
            parser.error("--lafan-window needs --data-format lafan")
        window_dir = save_dir / "window"
        line_range = write_lafan_window(
            data_path / f"{args.task_name}.npy", window_dir / f"{args.task_name}.npy", *args.lafan_window, args.margin
        )
        data_path = window_dir

    retargeter = RetargeterConfig()
    if not args.no_self_collision:
        self_collision = SelfCollisionConfig(
            enable=True, pairs=x2_self_collision_pairs(), tolerance=args.self_collision_tolerance
        )
        retargeter = replace(retargeter, self_collision=self_collision)
    task_config = TaskConfig()
    if args.data_format == "lafan":
        retargeter = replace(retargeter, foot_sticking_tolerance=0.02)
        task_config = replace(task_config, ground_range=(-10.0, 10.0))

    # robot_retarget.py resolves the robot model relative to the package directory
    os.chdir(PACKAGE_DIR)
    from holosoma_retargeting.examples.robot_retarget import main as retarget

    retarget(
        RetargetingConfig(
            task_type="robot_only",
            robot="x2",
            data_format=args.data_format,
            task_name=args.task_name,
            data_path=data_path,
            save_dir=save_dir,
            robot_config=RobotConfig(robot_type="x2"),
            motion_data_config=MotionDataConfig(data_format=args.data_format, robot_type="x2"),
            task_config=task_config,
            retargeter=retargeter,
        )
    )

    result = save_dir / f"{args.task_name}.npz"
    range_arg = f" --line-range {line_range[0]} {line_range[1]}" if line_range else ""
    print(
        "\nConvert to a tracking motion (from the retargeting package directory):\n"
        f"  python data_conversion/convert_data_format_mj.py --input_file {result} --output_fps 50"
        f" --output_name <OUT>_mj.npz --data_format {args.data_format} --object_name ground --once --headless"
        f"{range_arg} --robot x2"
    )


if __name__ == "__main__":
    main()
