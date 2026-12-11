"""Stills: X2 original | cap22 fixed | hands-on-thighs, side and front, at chosen frames; plus collision view of the new clip."""
import numpy as np, sys
D = "/tmp/claude-1000/-home-cai-holosoma/524fae50-0638-4dc8-81f4-c44c7b4cab88/scratchpad/deeper/thighs"
sys.path.insert(0, D)
import still
F = "/home/cai/holosoma/validation/results/x2_largebox_reference_fix/"
clips = [("X2 original", F + "sub3_largebox_003_mj.orig.npz"), ("cap22 fixed", F + "feetcom/cap22_fixed/sub3_largebox_003_mj.npz"),
         ("hands on thighs", sys.argv[1])]
frames = [int(x) for x in sys.argv[3].split(",")]
out = sys.argv[2]
qs = [np.load(p)["joint_pos"] for _, p in clips]
imgs = []
for t in frames:
    for (name, _), q in zip(clips, qs):
        imgs.append(still.render(q[t], "vis", az_off=-90.0, W=300, H=330, dist=2.0, label=f"{name} f{t} side"))
    imgs.append(still.render(qs[2][t], "vis", az_off=0.0, W=300, H=330, dist=2.0, label=f"thighs f{t} front"))
    imgs.append(still.render(qs[2][t], "vis", az_off=-45.0, W=300, H=330, dist=2.0, label=f"thighs f{t} 3/4"))
    imgs.append(still.render(qs[2][t], "col", az_off=-60.0, W=300, H=330, dist=1.6, label=f"thighs f{t} capsules"))
still.grid(imgs, 6).save(out)
