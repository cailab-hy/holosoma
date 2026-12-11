#!/usr/bin/env python3
"""Check that an overview video from render_loco_video.py shows the robot moving the way the simulator says it moved.

With a tracking camera the robot stays in the middle of the picture and the ground grid slides under it. This script
measures that slide in the rendered video and compares it with the slide predicted from the logged base motion:

  measured   cv2.phaseCorrelate on a strip at the bottom of the frame (ground only, below the robot's feet) between
             frames LAG control steps apart, median over the second half of each segment
  predicted  the logged base velocity (world frame, <video>.npz) moved through the same pinhole camera (position =
             base + offset, looking at base + target_offset, vertical fov from <video>.json): a ground point seen at
             the strip centre moves by -v * LAG * dt relative to the camera
Each translation segment passes when the measured and predicted pixel shifts point the same way (angle < 45 deg).
Turn and stand segments are listed for information only (the camera does not rotate, so the ground barely moves).

usage (holosoma python, repo root):
  python validation/results/x2_loco/fast_sac_eval/check_video_motion.py \
      validation/results/x2_loco/fast_sac_eval/videos/model_0050000_overview_plane.mp4 [--lag 5] [--strip 620 710]
Needs the .json and .npz written next to the video. Only for --view overview videos (one frame per control step).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def look_at(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rows: camera right, up, forward (world frame), z-up world."""
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, f])


def predicted_shift(base, vel, cam, fy, w, h, y_px, lag_s, ground_z):
    """Pixel shift (dx right, dy down) of the ground point seen at (w/2, y_px) after the camera moves by vel*lag_s."""
    pos = base + np.asarray(cam["offset"])
    tgt = base + np.asarray(cam["target_offset"])
    R = look_at(pos, tgt)
    ray = R.T @ np.array([0.0, -(y_px - h / 2) / fy, 1.0])  # pixel -> world direction (x right, y up, z forward)
    s = (ground_z - pos[2]) / ray[2]
    p = pos + s * ray  # ground point
    q = p - vel * lag_s  # same point relative to the moved camera (camera translation = base translation)
    c = R @ (q - pos)
    return np.array([fy * c[0] / c[2] + w / 2 - w / 2, -fy * c[1] / c[2] + h / 2 - y_px])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--lag", type=int, default=5, help="frames (control steps) between compared frames")
    ap.add_argument("--strip", type=int, nargs=2, default=(620, 710), help="pixel rows of the ground strip")
    args = ap.parse_args()

    import cv2

    video = Path(args.video)
    meta = json.loads(video.with_suffix(".json").read_text())
    log = np.load(video.with_suffix(".npz"))
    assert meta["view"] == "overview" and meta["repeat_each_frame"] == 1 and meta["slow_factor"] == 1
    w, h = meta["width"], meta["height"]
    fy = (h / 2) / math.tan(math.radians(meta["vertical_fov"]) / 2)
    dt = float(log["dt"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    y0, y1 = args.strip
    strip = frames[:, y0:y1].astype(np.float32)
    win = cv2.createHanningWindow((w, y1 - y0), cv2.CV_32F)
    root = log["root"]
    ground_z = float(np.median(root[:, 2]) - 0.65) if meta["terrain"] != "plane" else 0.0
    print(f"{meta['view']} {meta['terrain']}: {len(frames)} frames, lag {args.lag} frames = {args.lag * dt:.2f} s, "
          f"ground strip rows {y0}-{y1}")  # fmt: skip
    print(f"{'segment':20s} {'measured dx,dy (px)':>22s} {'predicted dx,dy (px)':>22s} {'angle':>7s}  result")
    results = []
    for seg in meta["segments"]:
        a, b = (round(t / dt) for t in seg["sim_t"])
        ks = range((a + b) // 2, b - args.lag, 2)
        meas, pred = [], []
        for k in ks:
            (dx, dy), _ = cv2.phaseCorrelate(strip[k], strip[k + args.lag], win)
            meas.append((dx, dy))
            vel = (root[k + args.lag, :3] - root[k, :3]) / (args.lag * dt)
            vel[2] = 0.0
            pred.append(predicted_shift(root[k, :3], vel, meta["camera"], fy, w, h, (y0 + y1) / 2,
                                        args.lag * dt, ground_z))  # fmt: skip
        m, p = np.median(meas, axis=0), np.median(pred, axis=0)
        translating = max(abs(c) for c in seg["command"][:2]) > 0
        ang = math.degrees(math.acos(np.clip(m @ p / (np.linalg.norm(m) * np.linalg.norm(p) + 1e-9), -1, 1)))
        ok = (ang < 45) if translating else None
        results.append(dict(label=seg["label"], measured=m.round(1).tolist(), predicted=p.round(1).tolist(),
                            angle_deg=round(ang, 1), passed=ok))  # fmt: skip
        verdict = "PASS" if ok else ("FAIL" if ok is False else "info")
        print(f"{seg['label']:20s} {m[0]:+9.1f},{m[1]:+9.1f}     {p[0]:+9.1f},{p[1]:+9.1f}     {ang:6.1f}  {verdict}")
    out = video.with_suffix(".motion_check.json")
    out.write_text(json.dumps(dict(video=str(video), lag_frames=args.lag, strip=[y0, y1], segments=results), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
