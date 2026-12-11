"""Per-frame static loads of the reference clips (no simulation, kinematics + qfrc_bias only)."""

import json
import sys

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from x2sim import CAP24, FOOT_GEOMS, HERE, NAMES, ORIG, WP, WR, build, load_clip, set_pose, torso_lean_deg


def foot_points(m, d, contact_tol=0.005):
    pts, all_pts = [], []
    for gname in FOOT_GEOMS:
        g = m.geom(gname)
        gid = g.id
        R = d.geom_xmat[gid].reshape(3, 3)
        c = d.geom_xpos[gid]
        half = m.geom_size[gid][1]
        r = m.geom_size[gid][0]
        for s in (-1, 1):
            p = c + R[:, 2] * half * s
            bottom = p[2] - r
            all_pts.append(p[:2])
            if bottom < contact_tol:
                pts.append(p[:2])
    return np.array(pts), np.array(all_pts)


def hull_margin(pts, xy):
    if len(pts) < 3:
        return float("nan")
    h = ConvexHull(pts)
    # equations: n.x + b <= 0 inside; margin = -max(n.x + b)
    return float(-np.max(h.equations[:, :2] @ xy + h.equations[:, 2]))


def scan(path):
    jp, fps = load_clip(path)
    m, d, qadr, vadr, jid = build(floor=False)
    rows = []
    for f in range(len(jp)):
        set_pose(m, d, qadr, jp[f])
        g_wp = float(d.qfrc_bias[vadr[WP]])
        g_wr = float(d.qfrc_bias[vadr[WR]])
        lean = torso_lean_deg(m, d)
        com = d.subtree_com[m.body("pelvis").id].copy()
        cp, ap = foot_points(m, d)
        rows.append(
            dict(
                f=f,
                wp=float(jp[f, 7 + WP]),
                g_wp=g_wp,
                g_wr=g_wr,
                lean=lean,
                com_margin_contact=hull_margin(cp, com[:2]),
                com_margin_flat=hull_margin(ap, com[:2]),
                n_contact_pts=len(cp),
                min_foot_z=float(min(d.geom_xpos[m.geom(g).id][2] - m.geom_size[m.geom(g).id][0] for g in FOOT_GEOMS)),
            )
        )
    return rows


if __name__ == "__main__":
    out = {}
    for tag, path in (("orig", ORIG), ("cap24", CAP24)):
        rows = scan(path)
        out[tag] = rows
        g = np.array([r["g_wp"] for r in rows])
        lean = np.array([r["lean"] for r in rows])
        print(f"== {tag}: waist-pitch static torque needed (qfrc_bias, + = forward/positive axis)")
        print(f"   min {g.min():.1f} max {g.max():.1f} Nm; |g|>24: {(np.abs(g) > 24).sum()} frames; |g|>23.9 & wp>0.2826 ...")
        for lo, hi in ((0, 105), (105, 210), (210, 325)):
            seg = slice(lo, hi)
            i = lo + int(np.argmax(np.abs(g[seg])))
            print(
                f"   frames {lo}-{hi - 1}: max |g| {abs(g[i]):.1f} Nm at f{i} (lean {lean[i]:.1f} deg, wp {rows[i]['wp']:.4f}, "
                f"com margin contact {rows[i]['com_margin_contact'] * 100:.1f} cm / flat {rows[i]['com_margin_flat'] * 100:.1f} cm); "
                f"max lean {lean[seg].max():.1f}"
            )
        for f in (30, 40, 45, 50, 55, 255, 265, 270, 275, 285, 290):
            r = rows[f]
            print(
                f"   f{f:3d} wp {r['wp']:.4f} g_wp {r['g_wp']:6.1f} g_wr {r['g_wr']:6.1f} lean {r['lean']:5.1f} "
                f"com margin contact {r['com_margin_contact'] * 100:5.1f} cm (pts {r['n_contact_pts']}) flat {r['com_margin_flat'] * 100:5.1f} cm  minfootz {r['min_foot_z'] * 1000:.1f} mm"
            )
        gr = np.array([r["g_wr"] for r in rows])
        print(f"   waist roll static torque: max |g| {np.abs(gr).max():.1f} Nm")
        # bins of lean
        print("   lean bin -> mean |g_wp|")
        for a, b in ((0, 15), (15, 25), (25, 35), (35, 45), (45, 55), (55, 65), (65, 75), (75, 85), (85, 100)):
            sel = (lean >= a) & (lean < b)
            if sel.any():
                print(f"     {a:3d}-{b:3d} deg: n {sel.sum():3d}  |g| mean {np.abs(g[sel]).mean():5.1f} max {np.abs(g[sel]).max():5.1f}")
    json.dump(out, open(f"{HERE}/frame_scan.json", "w"))
