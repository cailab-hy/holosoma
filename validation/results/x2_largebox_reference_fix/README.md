# X2 largebox reference: stoops within the waist motor (2026-12-08)

## Problem

The X2 retarget of `sub3_largebox_003` bends the trunk to 89° (stoop 1, frames 0-104) and 94° (stoop 2, frames
210-324), with waist_pitch on its stop. Holding that pose needs about 41 Nm of static gravity torque on
`waist_pitch_joint`. The waist motor gives 24 Nm, and under the soft PD gains (kp 40, kd 5, PD target within ±0.314
rad) at most 23.9 Nm at the 0.2826 rad soft limit. The reference also puts the hands at floor level (53 frames < 5 mm).

Both X2 FastSAC teachers carried the missing torque with their hands on the floor:

* old gains: 96% of frames 256-290;
* new gains: they also lagged in the rises and terminated.

G1 needs 24-27 Nm and its 50 Nm waist carries it, so its hands never touch the floor.

The gains stay because of sim2real, so the reference is edited instead.

## Edit (`build_largebox_reference.py`, "lean back")

Only the two stoops change: frames 0-112 and 198-324 are edited, and frames 113-197 are bit-identical to the original.

**Trunk.** In each edited frame the trunk turns back about its lateral axis by the smallest angle that brings the static
waist-pitch load under the cap minus 1.2 Nm. The same angle also keeps two quantities feasible for a perfect tracker:

* the waist-pitch torque from inverse dynamics (21-frame Savitzky-Golay derivatives), inside the PD envelope;
* the ZMP, inside the soles.

**Other joints.**

* waist_pitch is held at the soft limit 0.2826.
* The pelvis pitches back about the hip axis, so the root and every joint below the hip-pitch joints keep their values.
* Waist yaw and roll are re-solved, and the arms (shoulder pitch/roll, elbow) reach toward the original hand positions
  with at least 4.5 cm floor clearance.
* At the start of stoop 2 the feet move apart by 2.6 mm each, because the original soles are 1.2 mm apart there.

**Boundaries (`--wp-release 10`).** The clip holds waist_pitch at 0.3056 rad or more in every frame. The 10 edited
frames next to the kept carry frames (103-112 and 198-207) therefore ramp waist_pitch back to the clip value. Holding
0.2826 up to the boundary would force a one-frame 1.8° step: 6x the clip's largest waist_pitch speed, and 3.4x its
largest acceleration.

## Variants

| | orig | cap24 | cap22 | cap20 |
|---|---|---|---|---|
| static waist-pitch load, max (Nm) | 41.2 | 22.9 | 20.9 | 18.9 |
| trunk lean max, stoop 1 / 2 (deg) | 89.5 / 93.9 | 26.3 / 32.0 | 22.7 / 30.5 | 20.1 / 29.1 |
| lowest arm geom above floor, stoop 1 / 2 (cm) | -0.1 / -0.1 | 30.8 / 36.8 | 31.6 / 38.1 | 32.8 / 39.3 |
| largest joint change (hip pitch, deg) | - | 69.4 | 72.8 | 76.1 |
| static CoM margin in the fixed frames, min (cm) | -4.2 | 2.5 | 2.5 | 2.5 |
| waist demand over PD envelope (frames / max Nm) | 174 / 28.6 | 51 / 2.9 | 28 / 1.9 | 17 / 2.6 |

The PD-envelope row uses SG21 inverse dynamics against min(24, 40(q+0.314)+5qd) - 0.33 Nm friction
(`check_support_dynamics.txt`). The remaining excess is 0.4-0.8 N·m·s in total, against 68 N·m·s in the original.

All three variants pass `check_largebox_reference.py --release 10` (H1-H11): schema, FK, converter velocity
convention, waist load, waist band, hands, feet, limits, support, self-collision and untouched frames (`capXX/check.txt`).

The motion changes from a stoop with the hands on the floor to a squat with an upright trunk and the hands at knee height
(`render_side_stoop1.png`, `render_side_stoop2.png`). No edit of this clip can keep the floor reach under a 24 Nm
static cap: at 24 Nm the trunk can lean only about 25-30°.

## Compared with the G1 reference (`compare_g1_reference.py`, `compare_g1_reference.txt`)

The variants bend far less than the G1 clip does.

The binding limit in simulation is the PD envelope, not the effort limit. FastSAC keeps the PD target inside the joint
range, so the static waist-pitch torque is at most kp·(range + q):

| | waist-pitch PD envelope | deep-stoop static load | load / envelope |
|---|---|---|---|
| G1 (kp 28.5, ±0.52 rad) | 28.2 Nm at the soft limit, 29.6 Nm at the stop | 32 Nm | 108-114% |
| X2 (kp 40, ±0.314 rad) | 23.9 Nm at the soft limit, 25.1 Nm at the stop | 41 Nm | 163-172% |

The G1 effort limit is 50 Nm and the X2 limit is 24 Nm, but neither is reached statically. So in simulation the G1
reference also needs a few Nm from its waist stop, and the X2 original needs 15-17 Nm.

* **G1:** in the deep parts of both stoops the trunk leans 88-96° and the hands come to 1.6 cm above the floor (2% of
  the standing pelvis height).
* **X2 original:** the same pose (85-94°, hands on the floor).
* **X2 variants:** the trunk leans 17-31° and the hands stay at 46-58% of the standing pelvis height.

**Load against lean in the original X2 stoop frames:**

| trunk lean | load | share of the 24 Nm waist |
|---|---|---|
| 25-35° | 20 Nm | 84% |
| 35-45° | 26 Nm | 107% |
| 45-55° | 31 Nm | 127% |
| 85-97° | 40 Nm | 168% |

So within the PD envelope the X2 trunk cannot lean much more than about 35°. This does not change with a 48 Nm effort
limit under the current gains and target bounds (see `waist effort 24 vs 48` below).

A deeper bend needs the waist hard stop (±18°) to carry the rest: about 7 Nm at 50° and 17 Nm at 90°. Whether the real
X2 stop can do that is an open hardware question. A G1-like overload of about 110% of the envelope (26-27 Nm) would
allow about 40-45° of lean.

## Waist effort 24 vs 48 (audit, 2026-12-08)

Sources:

* The official AgiBot URDF v1.3.0 (X2 Ultra) gives 48 Nm for waist pitch/roll.
* AgiBot's README (agibot_x2_urdf, commit 60c5de5, 2026-09-08) calls the waist pitch/roll value a "drive
  configuration": 48 Nm on the flagship, 36 Nm on "X2 Ultra -N". It lists it apart from the 24 Nm peak-torque motor
  group.
* The 24 Nm figure is the PF52 motor value relayed by meetsitaram/GR00T-WholeBodyControl-X2. That repo marks rated vs
  peak as unresolved.
* GR00T-X2's "48 -> falls forward on real" remark has no log attached. Its documented hardware saturation concerns
  policies trained at 32-36 Nm. Its mechanism (waist kp about 12, action scale tied to the effort limit, unbounded PD
  targets) made the effort limit the policy's static torque command.

What 48 would change in our FastSAC env (targets within ±0.314, kp 40):

* Static pitch: at most 1.3 Nm more, within 0.028 rad of the stop.
* Dynamic pitch: damping-driven braking on 4-8% of steps, about 4 Nm more on average.
* Roll: 3-10% of steps; the roll envelope is 39 Nm.
* Largebox: nothing. In MuJoCo the waist rests on its stop at both 24 and 48.

24 is kept because it is the lowest candidate ceiling (24 / 36 / 48), so the simulation is never stronger than the
hardware. Revisit it if the waist kp is raised, the target bound is widened, the X2 PPO presets are used (effort-coupled
action scale), or a hardware test shows a sustained higher ceiling.

Audit scripts and outputs: `waist_effort_audit/` (`physics/expA.txt` MuJoCo hold test, `env/analysis2.txt` dataset torque statistics, `envelope.py`). The extracted dataset arrays that `env/analysis2.py` reads (`ex_*.npz`, about 200 MB each, written by `env/extract.py`) were not kept.

## Where the original-clip teachers fail (`failure_vs_rise.py`, `failure_vs_rise_ref.py`, `rise_joint_lag.py`)

The collect preset plays 2 s of default pose before the clip, so clip frame = motion_time_step - 100. This was checked
against the reference joints in the critic observation. Numbers are for the late 40% of each collection.

**Where and how often** (`failure_vs_rise.txt`):

* With the new gains, 90% of the in-clip bad-tracking failures come in the two rises: frames 60-104 (54%) and 285-324
  (37%).
* The worst bins are frames 70-74 and 300-304, about 0.2-0.3 s into each rise. There 36-41 of every 100 steps end in a
  failure, so almost no episode gets through.
* The old gains fail in the same places, at about a quarter of that rate.
* G1 fails in the rises at only 0.2-0.3 per 100 steps. Its failures come in the descents and holds, where it is too
  upright.

**What the robot is doing when it fails** (`rise_joint_lag.txt`):

* In 97-99% of the X2 rise failures the robot torso is still bent further forward than the reference (median 17° and
  32°).
* The lag is in the hips. The reference extends hip pitch from -130° to -37° over about 0.9 s, and at the failing
  steps the X2 hips are 28-34° behind. The waist is 7° less bent than the reference, because it stays off its stop.
* G1 hips track within +2 to +7°.

**Why, and what does not fix it:**

* Speed alone is not the cause. G1 rises just as fast: peak trunk rate 135-150°/s, against 130-146°/s for X2.
* The X2 starts each rise from a pose its waist cannot hold. The static load is 40 Nm and the dynamic load at the rise
  onset 45-51 Nm, against a 24 Nm PD envelope. So the X2 is propped on its hands and cannot lift the trunk at the
  reference pace.
* Slowing the rise would not fix this, because the static part alone is 40 Nm.
* The edited variants start the rise at 20-30° of lean, with static load at most 23 Nm and the dynamic demand built to
  stay inside the envelope.

### Hand contact: in the reference or learned?

Teacher states are reconstructed from the critic observations ("arrived" states, i.e. episodes that started at least
30 frames earlier).

**Reference.** The X2 reference itself puts the hands on the floor. In 49 frames the lowest arm geom is 1 mm below the
floor, and in 55 frames it is within 5 mm. These are the deep parts of both stoops. The G1 reference hovers 1.6-3 cm
above the floor and never comes within 1 cm.

**X2 teachers (both gains).**

* They follow the deep stoop: trunk lean 84-89° against 86-94° in the reference.
* Their hands are on the floor in 97-100% of deep-part states.
* The static waist load of those poses is 43 Nm, 181% of the 23.9 Nm PD envelope. The hands must therefore carry the
  rest: they push on the floor rather than just touching it.
* With the new gains the hands also stay down into the rises. At frames 70-79, 68% of states are still on the floor
  while the reference hands are 35 cm up. At frames 285-299 it is 97%, against 10 cm in the reference.

**G1 teacher.**

* It does not follow its reference down. The trunk leans about 50° against 87-96° in the reference, and the hands stay
  22-25 cm above the floor.
* That pose needs 26.7 Nm, about 90% of the G1 PD envelope.
* Both episode-data presets collect with the strict termination: anchor 0.5 m, projected-gravity 0.8, wrist/ankle
  0.25 m. This is the value logged in the run's holosoma_config.yaml; the relaxed `*_offline_collect` presets are not
  used.
* The G1 teacher sits on that boundary in the deep part: wrist error p90 0.24 m (max about 0.25), projected-gravity
  difference max 0.80. Its failures come where it is too upright.
* So the G1 teacher found the shallowest pose the termination allows that its waist can still hold (about 90% of its
  envelope).

**Why X2 cannot do the same.**

* To stay inside the strict termination without hands, X2 would need 45-56° of lean, which is 139-159% of its 23.9 Nm
  envelope.
* The shallow pose X2 can hold (cap22, scored as a perfect tracker against the original reference) is terminated in 89
  of the 90 deep frames.
* Hand support is not penalised: the hand collision cylinder is on `wrist_roll_link`, which is exempt from
  `undesired_contacts`. The X2 hands-down deep stoop also earns more reward per step (0.076) than the G1-style shallow
  pose (G1 0.024-0.026, X2 estimated 0.03-0.05).

A G1-style X2 teacher would therefore need two changes together, with kp/kd unchanged:

1. A hand-floor contact penalty: drop the wrist exemption and set the weight to -3.0.
2. A relaxed X2 termination: projected-gravity 1.05, wrist/ankle 0.5 m.

This is an inference; only training can show which pose the teacher then picks. Source: workflow `feet_g1like`,
checked against the logged config.

**What this means for the variants.** By waist loading, the G1 teacher (about 90% of its envelope) corresponds to X2
cap22 (87%). Between cap24 (96%) and cap20 (79%), cap22 sits closest.

### Foot contact in the reference (workflow `feet_g1like`, rechecked with the training MJCF)

**X2 only (retarget artifact).** The stance feet rock in pitch and dig into the floor:

* The deepest sole point is -21.4 mm, at f184 on the left foot.
* A sole is below -5 / -10 / -15 mm in 165 / 89 / 33 of the 325 frames.
* During stationary stance the lowest point p5 is -14 to -16 mm and the pitch wobble rms is about 1°. For example, the
  right foot goes from -5.2° to +6.1° over f0-17.
* G1, for comparison: deepest -2.1 mm, 0 frames below -5 mm, wobble 0.2-0.35°.

**Shared with G1 (source motion).**

* In the deep holds the heels are lifted 2-3 cm and the ankle roll sits at its ±15° limit.
* The carry shuffle steps land toe-first and slide 30-48 cm.
* The left foot slides about 45 cm in the stoop 1 rise.

**Effect on the teachers.** Both teachers plant their feet flat: pitch p50 -0.3 to -2.3°, roll about 0°, heel 3-12 mm.
So these artifacts are not the cause of the X2 failures.

**Possible fix (not applied).** Pin the stance feet with leg IK, plus a shared root-height correction. A prototype cut
the frames with penetration during stance from 96/153 to 1/4. It changed the knee by up to 9.7° and the root height
by up to 1 cm.

## Feet/CoM-fixed references (`feetcom/`, 2026-12-08)

The user saw the CoM sitting too far forward, the heels lifting and the soles rocking, and asked for a fix. Both pilot
references were rebuilt.

**`feetcom/orig_fixed/sub3_largebox_003_mj.npz`** (used by the G1-style pilot). Built by `fix_feet_com.py`:

* Stance feet are flat and pinned: no penetration, heels down. The xy/yaw pins are per stance phase, joined with C2
  blends.
* In the stoops the root moves back by up to 9-10 cm and up by 2.4 cm, with the upper body kept rigid in world, so the
  trunk lean and arm shape stay the same. The legs are re-solved by IK. The static CoM is at least 4 cm inside the
  feet in the holds (2 cm in step frames).
* A dynamic-ZMP QP keeps the perfect-tracker ZMP inside the soles in the stoop double-support frames.
* The hands are kept at least 2.3 cm above the floor.
* `arm_bump.py` then adds +4° to `left_shoulder_roll_joint` over f245-289 (10-frame C2 ramps), because the deeper hip
  flexion brought the left knee into the upper arm (-5.6 mm → +6.1 mm).

**`feetcom/cap22_fixed/sub3_largebox_003_mj.npz`** (used by the cap22 pilot).

* The same feet fix without the backward shift (`cap22_fixed/input_feet_fixed_noshift.npz`), then
  `build_largebox_reference.py --cap 22 --wp-release 10`.
* It passes `check_largebox_reference.py` H1-H11 against that input.

Checked with this folder's own scripts (`check_support_dynamics.analyse`, `compare_g1_reference.analyse`), separate
from the builder:

| | deepest sole | heel in holds | static CoM inside the feet, holds | lean max | waist load max | lowest arm geom |
|---|---|---|---|---|---|---|
| X2 original | -21.4 mm (165 frames < -5 mm) | 21 mm | -1.7 / -4.2 cm | 94° | 41.2 Nm | -0.1 cm |
| fixed original | 0.0 mm | 0 mm | +4.1 / +4.0 cm | 94° | 41.4 Nm | 2.3 cm |
| old cap22 | -21.4 mm | 21 mm | -8.6 / -5.1 cm (toes only) | 31° | 20.9 Nm | 31.6 cm |
| fixed cap22 | 0.0 mm | ≤ 1.7 mm | +7.7 / +7.6 cm | 30° | 20.9 Nm | 33.2 cm |

**Remaining (workflow verifiers):**

* Shared with the source motion: the left toe slides about 25 cm under load in the stoop 1 rise, and the clip end
  makes a perfect tracker tip back in 0.3 s free-base windows (f84-94, f300-314). Turning those slides into steps
  would be the proper fix.
* The fixed cap22 reaches the right ankle-pitch stop (-46°) in 8 frames.
* The fixed original's root is about 2 cm off at the clip ends.
* A few carry frames have the ZMP 0.5-1 cm closer to the edge than before. This comes from the feet pins.

Video: `feetcom/feetcom_references.mp4`.

## Pilot collections with the fixed references (2026-12-08, seed 1, `pilot_compare_20261208/`)

Both runs use the full protocol (10000 iterations, 256 recorded envs, about 2.5M rows):

* **cap22fc:** `x2_wbt_largebox_collect_pilot.sh PILOT=cap22fc`, default config.
* **G1-style:** `x2_wbt_largebox_g1like_pilot.sh`, fixed original, hand-contact penalty -3.0, termination ori 1.05 /
  wrist-ankle 0.5.

Numbers are for the late 40% of each collection (`compare.txt`). They were recomputed with independent code; the
reconstruction matches the sim-recorded tracking errors to within 1.4e-5 m (`verify_*`).

| | full runs from step 0 | motion-end % | hazard /100 steps, hold1/rise1/hold2/rise2 | trunk lean in holds | hands on floor |
|---|---|---|---|---|---|
| X2 baseline (original ref) | 0 / 1977 | 16.3* | 0.08 / 7.21 / 0.10 / 6.35 | 85-89° | ~100% (tripod) |
| **X2 cap22fc** | **384 / 690 (56%; plateau ~60%)** | **77.2** | **0.02 / 0.05 / 0.05 / 0.11** | 13-15° (ref 19-20°) | 0% |
| X2 G1-style | 0 / 2459 | 16.7* | 8.46 / 1.65 / 7.33 / 6.01 | 96-111° (nose-dive) | 2-4% |
| G1 | 95 / 1193 (still rising) | 38.8 | 1.21 / 0.23 / 1.29 / 0.26 | 49-52° (ref 88-96°) | 0% (hands on shins) |

\* The BASE and G1-style motion ends all come from episodes reset at frame 311 or later. Among episodes that start
before rise 2, the motion-end rate is 0%.

**cap22fc.**

* The result is stable: full-run rate by start decile goes 0 → 25 → 37 → 51 → 57 → 60%.
* The teacher squats upright, 5-10° under the reference. Its waist bends about half the reference (9 vs 16°).
* Feet stay flat. The waist load is about 16 Nm (65% of the limit), and the commanded torque matches the static load.
  No exploit was found.

**G1-style.** The hand penalty works: hands hover about 7 cm above the floor.

* In the holds the knees extend (82 → 37°) while the hips stay flexed. The robot pikes head-first, to a lean of about
  137° at termination.
* 98-99% of hold terminations come from the wrist error passing 0.5 m. The ori term cannot fire there.
* Episodes survive a median of 5 frames into a hold.
* A 30-55° shallow posture appears only in the last 5% of the collection, and there the waist sits at its 24 Nm clip
  half the time. No episode completes stoop 2. Under the strict rule, no episode gets through hold 1.

**G1 teacher.** It squats at about 50° with its hands resting on its shins (76-82% of samples within 2 cm). It switched
to this posture at 60-65% of the collection.

**Dataset note.** On done rows the stored `next_err_*` values are post-reset. Read terminal states from
`next_critic_observations` together with the clip at frame + 1.

## Deeper-stoop pilots (2026-12-09, seed 1)

The cap22fc teacher leans only 13-15°. The user asked for a deeper stoop and started two tracks at once.

**1. Hands on the thighs** (`thighs/`, pilot `validation/optional/x2_wbt_largebox_thighs_pilot.sh`, dataset tag
`thighsx`).

* The reference keeps the feet/CoM fix and leans 48-50° in the holds. The hand capsules (`wrist_roll_link`) rest on the
  outer-top of the thigh capsules, 4 cm above the knees, with 1-5 mm clearance. The elbows are out and the hand axis
  is aligned with the contact normal, so the normal force passes close to the weak wrist axes.
* Static load without the hands: waist pitch 33-35 Nm, against the 23.9 Nm envelope.
* With 40-53 N of total hand force (about 20% of the upper-body weight): waist 20 Nm and every joint at ≤ 0.85 of its
  limit. With the forces spread as evenly as possible, the worst ratio is 0.74.
* SG21 dynamics with the contact forces peak at 0.86. Without hand support, the 0.85-0.94 transition frames are near
  f106-111 and f209-212.
* Default reward and strict termination, except that the thigh links are also exempt from `undesired_contacts`. The
  wrists already are. (Correction, 2026-12-09: the G1 WBT presets, episode-data included, set
  `enable_self_collisions=True` at g1/experiment.py ~373; `robot.py:545` only holds the default.)
* Concerns:
  * The perfect-tracker ZMP is tight at f73-77 (independent check: -0.3 to -1.6 cm) and at f198-202.
  * The wrist margin depends on the direction of the load.
  * The pose is stylised: elbows out, elbow flexion up to 119°.
* `thighs/tools/*.py` are the builder and the checks. Some read scratch paths and are kept as records.

**2. 48 Nm waist** (pilot `validation/optional/x2_wbt_largebox_waist48_pilot.sh`, dataset tag
`waist48_fc_e48_b0.886_handw3.0`). This is a simulation experiment; the real 48 Nm capability is unverified.

* Waist pitch/roll effort 48 (CLI effort list).
* The waist-pitch PD target widens to ±0.886 rad through a new opt-in field, `RobotControlConfig.action_bound_override`
  (`src/holosoma/holosoma/config_types/robot.py`, helper `action_target_limits`). The field is used by all 12
  `_compute_action_boundaries` copies and is bit-identical when unset. kp/kd are unchanged, and the physical ±0.314
  stop, the limit penalty and the terminations still use the joint limits.
* Reference `feetcom/orig_fixed` (original depth), hand-floor penalty -3.0, strict termination.
* MuJoCo welded-pelvis check: the waist holds all 186 frames that are over 24 Nm off its stop, at about 40 Nm motor
  torque.
* Caveats:
  * The bound is symmetric, so forward targets widen too.
  * The SG21 demand exceeds 48 Nm in about 53 frames (2.9 N·m·s in total).
  * The kp ×0.9 randomisation margin is thin.
  * **Offline runs on this dataset must pass the same effort list and `action_bound_override`.** The MuJoCo backend
    still clips the waist at 24 Nm.

### Results (`pilot_compare_20261209/`; verified independently, `verify_*`)

Full runs are counted in the late 40% of each collection. The second figure is the censoring-safe window of episodes
started in [6000, 9399].

| | full runs | motion-end % | lean in holds | hands on floor | waist pitch | notes |
|---|---|---|---|---|---|---|
| cap22fc | 384/690 = 56% (57%) | 77 | 13-15° | 0% | ≤ 24 Nm (cmd ~16) | near plateau (~60%) |
| **thighsx** (rerun alone) | 348/704 = 49% (51%; last decile ~59%) | 72 | 43-45° (ref 50) | 0% | ≤ 24 Nm (cmd ~16) | hands on the thighs in 100% of hold rows |
| waist48 | 256/905 = 28% (30%; last decile ~43%, still rising) | 55 | 52-63° (ref 86-94) | 0% | cmd p50 38-41 Nm | needs a ≥ 40 Nm real waist |
| G1 | 95/1193 = 8% | 39 | 45-52° | 0% | | |

**thighsx.**

* The hands brace on the thighs: within 5 mm in 100% of hold rows (both hands 85-87%), and 97-99% of the contacts are
  on the thigh capsule.
* The estimated hand normal force is p50 79-84 N (p90 126-146 N), about 40% of the upper-body weight and about twice
  the design value. It is asymmetric: left 52 N, right 25 N.
* The commanded waist torque is about 16 Nm against a 30 Nm contact-free demand. The null test confirms the gap is
  carried by the hands.
* Risks:
  * Wrist pitch/roll sit at their 2.2 Nm clip in 49-51% of stoop frames (32-37% in the carry and in other teachers).
    The longest saturated run per stoop is 0.7-0.8 s.
  * Tangential/normal ratio is 0.44 (p90 0.74), so the hand-thigh friction must be about 0.45-0.75. Sim randomises
    friction over 0.3-1.6.
  * The teacher touches 7-9 cm above the knee, and its hand axis is 27-30° off the contact normal (the design had 3-5°).
* The first thighsx run, concurrent with waist48, hit a PhysX GPU out-of-memory at iteration ~1868 and was moved to
  `holosoma_trash/invalid_thighsx_physx_oom_20261209/`. Run contact-heavy pilots alone.

**waist48.**

* It holds one stable G1-like posture. The commanded waist pitch is above 24 Nm in 94-98% of hold steps, and the
  effective ceiling is 40×(0.886+q) ≈ 39-42 Nm.
* There is no forward-bound exploit.
* Each stoop needs more than 24 Nm for about 1.7-1.9 s and more than 36 Nm for about 1.0-1.2 s.

## X2 matched to G1: waist 48 Nm re-check (2026-12-09, `waist48_hardware_recheck/`)

The user's decision: G1 is the fixed baseline, and X2 is matched to G1's motion and environment.

**Verdict: about 48 Nm on the flagship X2 Ultra waist is plausible (about 60%).**

* AgiBot's v1.3.0 URDF, the AimDK model files and the x2_rl_deploy MuJoCo model all give ±48 for waist pitch/roll.
* The v1.4.0 README first listed waist pitch/roll in the "peak 24 → 36 N·m" motor group. Commit 60c5de5 then moved them
  to "drive configuration 48 → 36 N·m".
* Two Ø56 × 60 mm motor seats sit symmetrically in the torso, coaxial with neither waist axis. The waist is a U-joint
  with no room for a direct motor. This fits a two-motor parallel/differential waist (2 × 24), like G1's waist, which
  the repo models as a serial joint with doubled values (effort 50 = 2 × 25, kp = 2 × STIFFNESS_5020).

**Against it.** GR00T-X2's unlogged report that the robot saturates at 24, and their boot log points to -N hardware
(36 Nm). The firmware clamp and the thermal limits are unknown. In a differential drive the real limit is
|τp| + |τr| ≤ 48, not the per-axis box the sim uses.

**G1-matched bound.** G1's waist ceiling is its PD envelope, 29.6 Nm, which is 0.925 of its 32 Nm maximum static
load. With kp 40 fixed, the same ratio for X2 needs a target bound of 0.64 rad (38.2 Nm at the stop). The waist48 pilot
(0.886, 48 Nm) was about 25% relatively stronger than G1.

**Pilot (not run yet).** `validation/optional/x2_wbt_largebox_g1matched_pilot.sh`:

* `feetcom/orig_fixed` reference, effort 48, bound ±0.64.
* G1-like reward: no extra hand penalty, wrists exempt, weight -0.5.
* Strict termination, self-collisions on.
* Dataset tag `g1matched_fc_e48_b0.64`. For -N hardware use `WAIST_E=36 BOUND=0.59`.

**Hardware confirmation, in order:**

1. Model: the head-pitch joint is active only on -N; also check the nameplate, mass and the on-robot URDF.
2. HAL/MC torque and target clamps.
3. Ask AgiBot about the waist drive.
4. Pelvis-fixed isometric test: effort feed-forward 12 → 48 Nm in 2 s holds, with a load cell, temperatures and fault
   codes logged.

**Separate finding.** The repo X2 wrist pitch/roll effort is 2.2 Nm ("estimated"), but the official v1.3.0 URDF gives
4.8 Nm. This may explain why the X2 wrists saturate more often than G1's.

### G1-matched pilot result (`pilot_compare_20261209b/`, verified)

`x2_wbt_largebox_g1matched_pilot.sh`: effort 48, bound ±0.64, otherwise the default G1-like config.

**Outcome.** Full runs 308/784 = 39% in the late window and 40% in the safe window, still rising (57% in the last bin);
motion-end 64%. G1 reaches 8.6%.

**Behaviour.** The teacher takes a **four-point stance**: trunk lean 84-90°, hands planted in 98% of hold rows (both
hands 77-86%), arms straighter than the reference, hands 4-7 cm further forward.

* The hands carry about 40% of the static waist moment (81-95 N, 20-23% of body weight). The commanded waist torque is
  about 26 Nm against a 44 Nm contact-free demand.
* It rises cleanly (rise hazard 0.12/0.19).
* Hand contact on X2 is unpenalised: `wrist_roll_link` is exempt.

**Why G1 does not do the same.** G1 has the same exempt hand cylinder (on `wrist_yaw_link`), but its body cannot plant
its hands.

* G1's straight-arm reach is 0.76 of its leg length (X2: 0.88). At the reference hold, G1 has 1-3 cm of reach to spare
  (X2: 8-9 cm).
* G1's reference CoM sits at the toe line (+0.3 / -0.8 cm). X2's fixed reference has it 4.2 cm inside the feet.
* In its deep phase (iterations 2000-6000), G1 fell forward before its hands could reach the floor (hazard 12-37 per
  100 steps). It then retreated to about 50°, hands 23 cm up.
* Same-reference rewards on X2: deep with hands earns 0.073 per step, shallow without hands 0.057 (27% less), and the
  hand-floor contact costs about 0.

So "same rules" does not mean "same motion": the hands-down option exists only for X2.

Datasets also show rare wrist joint-velocity spikes of 40-86 rad/s when the hands are planted (GM and BASE). Clip them
before normalisation in offline training.

### G1-matched + hand-floor penalty (`pilot_compare_20261209c/`, verified)

Config: `x2_wbt_largebox_g1matched_pilot.sh` with `HAND_W=-3.0`.

**Outcome.** Full runs 25.8% in the late window and 27.4% in the safe window, still rising (38-41% in the last bins).
That is about the same as waist48 and below the G1-matched run without the penalty (40%). G1 reaches 8.6%.

**Posture.**

* Trunk lean in the holds is 52/56°, against 49/52° for the G1 teacher; hands are on the floor in 1% of hold rows.
* The leg and arm posture differs from G1's. It is a deeper, wide-knee squat: thigh 76° from vertical (G1 60°), hip
  pitch -118° (G1 -85°), waist pitch only 10° (G1 24°). The arms hang outside the knees with the hands 8-10 cm above
  the floor.
* The G1 teacher is a half squat with its **hands resting on its knees** (hand-leg distance p50 1.1 cm, under 1 cm in
  45-47% of hold rows). G1's WBT presets run with self-collisions on, so that bracing can carry load.

**Waist.**

* The commanded waist pitch is above 24 Nm in 85% of hold steps and above 36 Nm in 24-30%.
* The waist hits its stop about twice per stoop (86-92% of stoops, about 0.1 s in total, arriving at about 2 rad/s).
  The stop carries dynamic load there.
* The soft-limit penalty costs 6-14× more than the contact penalty the run actually pays.

**Implication.** By posture, thighsx (hands braced on the thighs at 43-45°, 24 Nm) resembles the G1 teacher's
hands-on-knees half squat more than HP does. HP matches G1 only in trunk angle.

## Known limits

**Heels lifted.** In both deep parts (frames 32-55 and 284-299) the reference keeps the original feet with the heels
lifted 2 cm. With the trunk upright, the CoM is 4-9 cm behind the toes, so a perfect tracker standing on its toes would
tip back. With the heels down the CoM is 5.7 cm or more inside the soles. A policy is expected to drop the heels, at the
cost of a few degrees of ankle orientation error. This is not tested yet.

**No box.** The box is not simulated for X2 or G1, so the higher hands change only the tracking target.

**Static cap vs dynamics.** cap24 sits at 96% of the PD envelope in the holds, so it is the most likely to fail.

## Reproduce

Run from the repository root with the retargeting environment. Each build takes about 20 s, and the output is
byte-identical.

```
python -B validation/results/x2_largebox_reference_fix/build_largebox_reference.py \
    validation/results/x2_largebox_reference_fix/sub3_largebox_003_mj.orig.npz \
    validation/results/x2_largebox_reference_fix/cap20/sub3_largebox_003_mj.npz --cap 20 --wp-release 10
python -B validation/results/x2_largebox_reference_fix/check_largebox_reference.py \
    validation/results/x2_largebox_reference_fix/sub3_largebox_003_mj.orig.npz \
    validation/results/x2_largebox_reference_fix/cap20/sub3_largebox_003_mj.npz --cap 20 --release 10
python -B validation/results/x2_largebox_reference_fix/check_support_dynamics.py
```

The default clip (`data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz`) is not replaced yet.
Collection pilots that use a variant through a motion-file override:
`PILOT=cap20 bash validation/optional/x2_wbt_largebox_collect_pilot.sh`.
