"""Side-by-side video X2 original | cap22 fixed | hands on thighs, via render_reference_video.py (the new clip is
registered in compare_g1_reference.CLIPS at runtime; the repo scripts are not edited).
usage (retargeting python, repo root, MUJOCO_GL=egl): python -B render_video.py CLIP.npz OUT.mp4 [--slow 1]"""
import os
import sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/cai/holosoma/validation/results/x2_largebox_reference_fix")
import compare_g1_reference as C  # noqa: E402
import render_reference_video as RV  # noqa: E402

clip, out = sys.argv[1], sys.argv[2]
C.CLIPS["X2 thighs"] = ("x2", clip)
sys.argv = [sys.argv[0], out, "--panels", "X2 orig", "X2 cap22 fixed", "X2 thighs",
            "--labels", "X2 original", "cap22 fixed", "thighs (load w/o hands)"] + sys.argv[3:]
RV.main()
