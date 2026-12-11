"""Signed / phase breakdown of the unclipped waist PD torque from the extracted npz files."""
import numpy as np

KP, KD = 40.0, 5.0
LIM = (0.314, 0.488)
NAMES = ("waist_pitch", "waist_roll")


def load(tag):
    d = np.load(f"ex_{tag}.npz")
    gs = d["next_global_step"]
    late = gs >= 0.7 * gs.max()
    ep = d["episode_id"]
    first = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
    last = np.r_[first[1:], len(ep)] - 1
    row_ep = np.repeat(np.arange(len(first)), last - first + 1)
    succ = (d["next_done_motion_ends"][last] > 0) & ~(d["next_done_bad_tracking"][last] > 0)
    return d, late, succ[row_ep]


for tag in ("largebox", "kick2", "dance1"):
    d, late, succ = load(tag)
    print(f"===== {tag}  late rows {late.sum()}")
    for j, nm in enumerate(NAMES):
        q, qd, a = d["q"][:, j], d["qd"][:, j], d["a"][:, j]
        tp, td = KP * (a - q), -KD * qd
        t0 = tp + td
        t1 = KP * (a - d["qn"][:, j]) - KD * d["qdn"][:, j]
        m = late
        lim = LIM[j]
        hi = m & (np.abs(t0) > 24)
        print(f" {nm}: late frac tau0<-24 {np.mean(t0[m] < -24):.4f}  >+24 {np.mean(t0[m] > 24):.4f}  | tau1<-24 {np.mean(t1[m] < -24):.4f} >+24 {np.mean(t1[m] > 24):.4f}")
        print(f"   q_rel signed p5/p50/p95: {np.percentile(q[m], [5, 50, 95]).round(3)}  ref p50 {np.median(d['ref'][m, j]):.3f}")
        print(f"   among |tau0|>24 rows: static part |kp(a-q)|>24 {np.mean(np.abs(tp[hi]) > 24):.3f}; |kp(a-q)| p50 {np.median(np.abs(tp[hi])):.1f} Nm; |kd qd| p50 {np.median(np.abs(td[hi])):.1f} Nm; |qd| p50 {np.median(np.abs(qd[hi])):.2f} rad/s;"
              f" |a|>0.95 bound {np.mean(np.abs(a[hi]) > 0.95 * lim):.3f}; |q|>0.9lim {np.mean(np.abs(q[hi]) > 0.9 * lim):.3f}")
        # static envelope check: max over the bound of kp*(a-q) for the observed q
        env_static = KP * (lim + np.abs(q[m]))
        print(f"   static envelope kp*(lim+|q|) over late rows: p50 {np.median(env_static):.1f} p95 {np.percentile(env_static, 95):.1f} Nm; frac > 24: {np.mean(env_static > 24):.4f}")
        # excess that 48 would add, summed impulse per late row, in N m s (per step 0.02 s), and per step mean
        ex = np.clip(np.abs(t0[m]), 24, 48) - 24
        print(f"   48-vs-24 extra torque: mean over late rows {ex.mean():.3f} Nm (= {ex.mean() / 24 * 100:.2f}% of 24), on affected rows mean {ex[ex > 0].mean():.2f} p95 {np.percentile(ex[ex > 0], 95):.2f} Nm")
    if tag == "largebox":
        fr = d["motion_time_step"] - 100
        print("  waist_pitch per 10-frame window, late rows (all episodes): frame  n  q_p50  q>0.2826  q>0.307  a_p50  a<-0.298  tau_p50  tau_p5  tau<-24  tau>24  static<-24")
        q, qd, a = d["q"][:, 0], d["qd"][:, 0], d["a"][:, 0]
        tp = KP * (a - q)
        t0 = tp - KD * qd
        for f0 in range(-20, 335, 10):
            mm = late & (fr >= f0) & (fr < f0 + 10)
            if mm.sum() < 50:
                continue
            print(f"   {f0:4d} {mm.sum():6d} {np.median(q[mm]):6.3f} {np.mean(q[mm] > 0.2826):7.3f} {np.mean(q[mm] > 0.307):7.3f} {np.median(a[mm]):6.3f} {np.mean(a[mm] < -0.298):7.3f}"
                  f" {np.median(t0[mm]):7.2f} {np.percentile(t0[mm], 5):7.2f} {np.mean(t0[mm] < -24):7.3f} {np.mean(t0[mm] > 24):7.3f} {np.mean(tp[mm] < -24):7.3f}")
