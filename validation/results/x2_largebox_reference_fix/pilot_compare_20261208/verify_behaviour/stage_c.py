#!/usr/bin/env python3
"""Stage C (retargeting python, MuJoCo): FK metrics on sampled reconstructed states + renders.
usage: MUJOCO_GL=egl python -B stage_c.py FEAT_DIR SAMPLE_DIR OUT_DIR
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO = "/home/cai/holosoma"
XML = {"g1": f"{REPO}/src/holosoma/holosoma/data/robots/g1/g1_29dof.xml",
       "x2": f"{REPO}/src/holosoma/holosoma/data/robots/x2/x2_ultra_29dof.xml"}
CLIP = {"BASE": "src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz",
        "CAP": "validation/results/x2_largebox_reference_fix/feetcom/cap22_fixed/sub3_largebox_003_mj.npz",
        "G1S": "validation/results/x2_largebox_reference_fix/feetcom/orig_fixed/sub3_largebox_003_mj.npz",
        "G1": "src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"}
WP_LIM = {"x2": 0.314, "g1": 0.52}


def build(rb, floor):
    spec = mujoco.MjSpec.from_file(XML[rb])
    for p in list(spec.pairs):
        spec.delete(p)
    for e in list(spec.excludes):
        spec.delete(e)
    if floor:
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [5, 5, 0.1]
        g.rgba = [0.82, 0.84, 0.86, 1]
        g.contype = 0
        g.conaffinity = 0
        l = spec.worldbody.add_light()
        l.pos = [0, 0, 4]
        l.dir = [0, 0, -1]
        l.diffuse = [0.7, 0.7, 0.7]
    m = spec.compile()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m, mujoco.MjData(m)


def lowest(m, d, g):
    p, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return p[2] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return p[2] - abs(R[2, 2]) * s[1] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return p[2] - np.abs(R[2]) @ s
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return p[2] - abs(R[2, 2]) * s[1] - s[0] * np.sqrt(max(0.0, 1 - R[2, 2] ** 2))
    return p[2] - m.geom_rbound[g]


class Robot:
    def __init__(self, rb, floor=False):
        self.rb = rb
        self.m, self.d = build(rb, floor)
        m = self.m
        Bk, Jk, Gk = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_GEOM
        bn = lambda g: mujoco.mj_id2name(m, Bk, m.geom_bodyid[g])
        gn = lambda g: mujoco.mj_id2name(m, Gk, g) or ""
        col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self.arm = [g for g in col if any(k in bn(g) for k in ("elbow", "wrist", "hand"))]
        self.armfull = [g for g in col if any(k in bn(g) for k in ("shoulder", "elbow", "wrist", "hand"))]
        self.leg = [g for g in col if any(k in gn(g) for k in ("thigh", "shin", "hip", "brace"))]
        self.footL = [g for g in col if bn(g) == "left_ankle_roll_link"]
        self.footR = [g for g in col if bn(g) == "right_ankle_roll_link"]
        self.head = [g for g in col if "head" in gn(g)]
        self.torso = [g for g in col if bn(g) in ("torso_link", "pelvis") and "head" not in gn(g)]
        self.torso_b = mujoco.mj_name2id(m, Bk, "torso_link")
        self.pelvis_b = mujoco.mj_name2id(m, Bk, "pelvis")
        self.footb = [mujoco.mj_name2id(m, Bk, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.wp_dof = m.jnt_dofadr[mujoco.mj_name2id(m, Jk, "waist_pitch_joint")]
        self.wp_q = m.jnt_qposadr[mujoco.mj_name2id(m, Jk, "waist_pitch_joint")]

    def qadr(self, names):
        Jk = mujoco.mjtObj.mjOBJ_JOINT
        return np.array([self.m.jnt_qposadr[mujoco.mj_name2id(self.m, Jk, str(n))] for n in names])

    def set_state(self, qa, q29, Rrob, pp):
        """pelvis orientation from the reconstructed torso orientation and the joint chain."""
        m, d = self.m, self.d
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[qa] = q29
        mujoco.mj_kinematics(m, d)
        Rtp = d.xmat[self.torso_b].reshape(3, 3).copy()  # torso in pelvis frame (pelvis = identity)
        Rp = Rrob @ Rtp.T
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, Rp.reshape(-1))
        d.qpos[:3] = pp
        d.qpos[3:7] = quat
        d.qvel[:] = 0
        d.qacc[:] = 0
        mujoco.mj_inverse(m, d)  # also runs FK

    def metrics(self):
        m, d = self.m, self.d
        fl = min(lowest(m, d, g) for g in self.footL)
        fr = min(lowest(m, d, g) for g in self.footR)
        dist = 1.0
        ft = np.zeros(6)
        for a in self.arm:
            for b in self.leg:
                dist = min(dist, mujoco.mj_geomDistance(m, d, a, b, 0.5, ft))
        tz = d.xmat[self.torso_b].reshape(3, 3)[:, 2]
        return dict(lean=np.degrees(np.arccos(np.clip(tz[2], -1, 1))),
                    hand=min(lowest(m, d, g) for g in self.arm),
                    foot_low=min(fl, fr), foot_high=max(fl, fr),
                    head=min(lowest(m, d, g) for g in self.head),
                    torso_low=min(lowest(m, d, g) for g in self.torso),
                    arm_leg=dist,
                    load=abs(d.qfrc_inverse[self.wp_dof]),
                    wp=d.qpos[self.wp_q])


def render(rob, renderer, label, ref=False):
    m, d = rob.m, rob.d
    mujoco.mj_forward(m, d)
    fx = np.mean([d.xmat[b].reshape(3, 3)[:, 0] for b in rob.footb], axis=0)
    heading = np.degrees(np.arctan2(fx[1], fx[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    pel = d.xpos[rob.pelvis_b]
    cam.lookat[:] = [pel[0], pel[1], 0.55]
    cam.distance = 2.3
    cam.azimuth = heading + 90
    cam.elevation = -8
    renderer.update_scene(d, camera=cam)
    img = Image.fromarray(renderer.render())
    dr = ImageDraw.Draw(img)
    for i, line in enumerate(label.split("\n")):
        dr.text((6, 4 + 13 * i), line, fill=(200, 0, 0) if not ref else (0, 0, 160))
    return img


def main(fd, sd, out):
    os.makedirs(out, exist_ok=True)
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    for tag in ("BASE", "CAP", "G1S", "G1"):
        s = dict(np.load(f"{sd}/samples_{tag}.npz"))
        rb = str(s["robot"])
        rob = Robot(rb)
        qa = rob.qadr(s["dof_names"])
        groups = {k[4:]: v for k, v in s.items() if k.startswith("sel_")}
        # extra group: last 5% of the collection, hold1 (G1S / G1 / BASE / CAP)
        f = np.load(f"{fd}/feat_{tag}.npz")
        gs, fr, sf = f["gs"], f["frame"], f["start_frame"]
        u = (gs - gs.min()) / (gs.max() - gs.min())
        lr = f["lean_rec"]
        rng = np.random.default_rng(1)
        for nm, (a, b) in (("hold1_last5", (30, 60)), ("hold2_last5", (255, 285))):
            c = np.flatnonzero((u >= 0.95) & (fr >= a) & (fr < b) & (sf <= fr - 30))
            if len(c) == 0:
                continue
            pick = np.sort(rng.choice(c, min(300, len(c)), replace=False))
            base = len(s["rows"])
            for key, src in (("frame", "frame"), ("lean_rec", "lean_rec"), ("gs", "gs")):
                s[key] = np.r_[s[key], f[src][pick]]
            s["q29"] = np.r_[s["q29"], f["q29"][pick]]
            s["Rrob"] = np.r_[s["Rrob"], f["Rrob"][pick]]
            s["pp"] = np.r_[s["pp"], f["pp"][pick]]
            s["rows"] = np.r_[s["rows"], pick]
            groups[nm] = np.arange(base, base + len(pick))
        mets = []
        for i in range(len(s["rows"])):
            rob.set_state(qa, s["q29"][i], s["Rrob"][i].astype(np.float64), s["pp"][i].astype(np.float64))
            mets.append(rob.metrics())
        M = {k: np.array([x[k] for x in mets]) for k in mets[0]}
        P(f"\n######## {tag} ({rb}) FK on reconstructed states (training MJCF, contacts off); heights in cm")
        P(f"{'group':14s} {'n':>4s} | {'lean p50':>8s} {'lean(rec)':>9s} | {'hand<1cm':>8s} {'hand p50':>8s} | {'foot low':>8s} {'foot hi':>7s} | {'head p50':>8s} {'head p10':>8s} {'trunk low':>9s} |"
              f" {'arm-leg p50':>11s} {'<2cm':>5s} | {'load p50':>8s} {'load p90':>8s} | {'wp>0.9':>6s}")
        for g, idx in groups.items():
            if len(idx) == 0:
                continue
            k = lambda x: x[idx]
            P(f"{g:14s} {len(idx):4d} | {np.median(k(M['lean'])):8.0f} {np.median(s['lean_rec'][idx]):9.0f} | {100*np.mean(k(M['hand'])<0.01):7.0f}% {100*np.median(k(M['hand'])):8.1f} |"
              f" {100*np.median(k(M['foot_low'])):8.1f} {100*np.median(k(M['foot_high'])):7.1f} | {100*np.median(k(M['head'])):8.1f} {100*np.percentile(k(M['head']),10):8.1f}"
              f" {100*np.median(k(M['torso_low'])):9.1f} | {100*np.median(k(M['arm_leg'])):11.1f} {100*np.mean(k(M['arm_leg'])<0.02):4.0f}% |"
              f" {np.median(k(M['load'])):8.1f} {np.percentile(k(M['load']),90):8.1f} | {100*np.mean(k(M['wp'])>0.9*WP_LIM[rb]):5.0f}%")
        np.savez(f"{out}/fk_{tag}.npz", **M, frame=s["frame"], lean_rec=s["lean_rec"], **{"grp_" + g: v for g, v in groups.items()})
        # ---------- renders: robot states (top) and the reference at the same frame (bottom)
        robR = Robot(rb, floor=True)
        qaR = robR.qadr(s["dof_names"])
        clip = np.load(f"{REPO}/{CLIP[tag]}")
        want = {"BASE": ["hold1_late", "rise1_late", "hold2_late", "rise2_late"],
                "CAP": ["hold1_late", "rise1_late", "hold2_late", "rise2_late"],
                "G1S": ["hold1_late", "hold2_late", "hold1_late:p90", "hold1_last5:shallow"],
                "G1": ["hold1_late", "rise1_late", "hold2_late", "rise2_late"]}[tag]
        renderer = mujoco.Renderer(robR.m, 420, 360)
        tiles = []
        for w in want:
            g, _, mode = w.partition(":")
            if g not in groups or len(groups[g]) == 0:
                continue
            idx = groups[g]
            lean_g = M["lean"][idx]
            hand_g = M["hand"][idx]
            if mode == "p90":
                target = np.percentile(lean_g, 90)
                j = idx[np.argmin(np.abs(lean_g - target))]
            elif mode == "shallow":
                ok = (lean_g >= 30) & (lean_g <= 55) & (hand_g > 0.10)
                if not ok.any():
                    continue
                idx2 = idx[ok]
                lg2 = M["lean"][idx2]
                j = idx2[np.argmin(np.abs(lg2 - np.median(lg2)))]
            else:
                z = np.abs(lean_g - np.median(lean_g)) / (np.std(lean_g) + 1e-6) + np.abs(hand_g - np.median(hand_g)) / (np.std(hand_g) + 1e-6)
                j = idx[np.argmin(z)]
            robR.set_state(qaR, s["q29"][j], s["Rrob"][j].astype(np.float64), s["pp"][j].astype(np.float64))
            fr_j = int(s["frame"][j])
            top = render(robR, renderer, f"{tag} {w} frame {fr_j}\nlean {M['lean'][j]:.0f} deg, hand {100*M['hand'][j]:.0f} cm\nhead {100*M['head'][j]:.0f} cm, load {M['load'][j]:.0f} Nm")
            # reference
            robR.d.qpos[:] = clip["joint_pos"][fr_j]
            mujoco.mj_forward(robR.m, robR.d)
            tz = robR.d.xmat[robR.torso_b].reshape(3, 3)[:, 2]
            bot = render(robR, renderer, f"reference frame {fr_j}\nlean {np.degrees(np.arccos(tz[2])):.0f} deg", ref=True)
            col = Image.new("RGB", (420, 720))
            col.paste(top, (0, 0))
            col.paste(bot, (0, 360))
            tiles.append(col)
            P(f"[render] {tag} {w}: row {int(s['rows'][j])} frame {fr_j} lean {M['lean'][j]:.0f} hand {100*M['hand'][j]:.1f} cm head {100*M['head'][j]:.1f} cm arm-leg {100*M['arm_leg'][j]:.1f} cm load {M['load'][j]:.1f}")
        if tiles:
            grid = Image.new("RGB", (420 * len(tiles), 720), (255, 255, 255))
            for i, t in enumerate(tiles):
                grid.paste(t, (420 * i, 0))
            grid.save(f"{out}/render_{tag}.png")
        renderer.close()
    open(f"{out}/stage_c.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
