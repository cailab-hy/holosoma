# X2 loco FastSAC: evaluation of the 50k policy

## Contents

- [The policy](#the-policy)
- [Short answer](#short-answer)
- [Setup](#setup)
- [Results](#results)
- [Videos](#videos)
- [Deployment notes](#deployment-notes)
- [Not checked yet](#not-checked-yet)
- [Files and reproduction](#files-and-reproduction)

## The policy

| | |
|---|---|
| Run | `logs/hv-x2-manager/20261209_114145-x2_ultra_29dof_loco_fast_sac_seed1-locomotion` |
| Preset | `exp:x2-ultra-29dof-fast-sac` (G1 `g1_29dof_fast_sac` port with two foot-impact penalties, see [`../foot_impact/README.md`](../foot_impact/README.md)) |
| Training | 2026-12-09, 20:41 to 23:52, 50000 iterations |
| Policy evaluated | `model_0050000.pt` / `.onnx`, with a few checks on `model_0020000` |
| Convergence | about 10-20k iterations: episode length about 995 of 1000 steps, 1% contact terminations, penalty curriculum at 1.0 from about 10k |

**How the results were checked.**
- Measurements were taken on 2026-12-10.
- Every number below was recomputed by an independent verifier from the raw npz files; workflow `wf_3413cbd1-7ae` produced three reports with a verifier pass on each.
- Where a verifier corrected a report, the corrected value is used.

## Short answer

The policy walks robustly in simulation:
- no falls in 20 s rollouts on the flat plane (224 envs) or on the training rough terrain (224 envs);
- no falls in the 18-command tracking sweep (288 envs);
- under the pushes it was trained with (up to about 1.4 m/s), 0.8% or fewer falls per push.

Compared with the earlier PPO port at iteration 2200:
- the feet hit the ground about 30-35% slower;
- the feet hit the ground about 30-35% softer.

The stomping is reduced, not gone:
- The sole still reaches the ground at about 0.6 m/s. The target was 0.35-0.4 m/s or less.
- An impact transient of about 1.4 BW remains 5-25 ms after contact. PPO had 2.3-2.5 BW at 0-10 ms.

Weak points:
- **Tracking undershoot.**
  - Forward: 68% of a 1.0 m/s command.
  - Backward: tops out at about -0.55 m/s.
  - Sideways: about 30% of a 1.0 m/s command.
- **Waist roll** uses 80-90% of its 24 Nm limit (p99) while walking.
- **Hip roll** sits at its hard stop about 5% of the time when side-stepping or turning.
- **Wrist chatter (sim-only).** A simulator-side 100 Hz chatter appears on the 2.2 Nm wrists in about 20% of envs.
- **Robot variant.** Everything here was measured in IsaacSim on robots with the training startup randomization.

## Setup

- **Rollout code.** The rollouts use the run's own eval config, through the same code path as [`measure_foot_impact.py`](../foot_impact/measure_foot_impact.py):
  - the algo class comes from the saved config;
  - FastSAC acts with its deterministic tanh mean;
  - commands are overwritten before every control step;
  - pushes are off unless stated.
- **Startup randomization is kept**:
  - mass: total 40.9-47.2 kg;
  - base CoM: ±5 cm;
  - friction: 0.5-1.25;
  - kp/kd: ×0.9-1.1;
  - action delay: 0-1 step.
  The nominal robot was not run on its own; see [Not checked yet](#not-checked-yet).
- **Eval differs from training in two ways**:
  - all envs of a block share one gait-phase clock, fixed at a phase offset of [0, -π] and 1.0 Hz;
  - on the rough terrain, all envs start on the same tile.
  Touchdowns are therefore correlated, and the effective sample sizes are smaller than the event counts.
- **Torque logging.** holosoma computes an explicit PD at every 200 Hz physics step, kp·(0.25·a + default − q) − kd·q̇. It clips the result to the effort limits and sends it through IsaacLab IdealPD, which has zero stiffness and damping and passes the torque through. [`measure_extended.py`](measure_extended.py) logs the unclipped and the applied torque at 200 Hz by wrapping `_compute_torques` inside its own process. Two checks show the wrapping does not change anything:
  - IsaacLab's `applied_torque` matches holosoma's torque exactly;
  - the rollout is bitwise identical to the run without logging.

## Results

### Velocity tracking

Flat plane, 16 envs per command. Each value is the mean after 2 s in the base yaw frame, so the start-up is excluded.

| command | achieved |
|---|---|
| vx 0.25 / 0.5 / 0.75 / 1.0 | 0.23 / 0.44 / 0.58 / 0.68 |
| vx -0.25 / -0.5 / -0.75 / -1.0 | -0.18 / -0.42 / -0.51 / -0.55 |
| vy +0.5 / -0.5 / +1 / -1 | +0.24 / -0.23 / +0.31 / -0.29 |
| yaw rate +0.5 / -0.5 / +1 / -1 | +0.45 / -0.42 / +0.93 / -0.90 |
| (vx, vy, yaw) = (0.5, 0.3, 0.5) | (0.40, 0.13, 0.43) |

- **Forward and lateral.** Speed still rises at the top of the command range, so it has not reached a hard ceiling. It does undershoot the training range of [-1, 1] by a wide margin.
- **Backward.** Saturates at about -0.55 m/s.
- **Off-axis drift.** 0.04 m/s or less.
- **Rough terrain.** Tracking is almost the same: vx 1.0 gives 0.65 for one env in the video run.
- **Heading drift.** With a yaw command of 0 in the video run, forward walking drifts clockwise by 2-5° per segment, reaching -11 to -17° by 31 s. This is one env with randomized parameters; it has not been checked on the nominal robot.

Figure: [`extended/fig_tracking_sweep.png`](extended/fig_tracking_sweep.png).

### Pushes

- **How the pushes were applied.** The push overwrites the base xy velocity, as training does ("set"). Pushes come every 4 s, in a random horizontal direction, 128 pushes per cell. Training pushes are U(-1, 1) m/s per axis every 5-10 s, at most about 1.4 m/s.
- **Counting.** A fall is any termination, which only fires on pelvis, torso, shoulder or hip contact. Knee or hand contact therefore counts as survival.

Falls per push:

| push | 0.5 m/s | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| walking, vx 0.5 | 0% | 0.8% | 3.9% | 15.6% |
| standing | 0% | 0% | 4.7% | 59.4% |

- **Pure velocity-change pushes ("add").** Similar: walking 0 / 0.8 / 6.2 / 18.8%, standing 0 / 0.8 / 7.8 / 53.1%.
- **Recovery time** (median, walking), the time for the base velocity to recover: 1.0 / 1.2 / 1.4 / 1.7 s.
- **Direction.** At 2 m/s, walking falls come mostly from sideways pushes:
  - front and back: 0-6%;
  - left: 15-31%;
  - right: 46-48%.
  The left/right difference is tentative, because each env keeps its own randomized parameters for the whole run.

Figure: [`extended/fig_push_robustness.png`](extended/fig_push_robustness.png).

### Foot impact compared with PPO iteration 2200

The PPO policy is undertrained at this checkpoint (it walks only 0.40 m/s at a vx 1.0 command), so part of the difference can come from training maturity. All values are medians per command.

| | PPO 2200 | FastSAC 20k | FastSAC 50k |
|---|---|---|---|
| sole speed at contact (extrapolated), m/s | 0.84-0.95 | 0.58-0.68 | 0.55-0.65 |
| touchdowns with speed ≤ 0.4 m/s | 0% | 0% | 0-0.8% |
| peak of the 20 ms moving-average force, BW | 1.74-1.88 | | 1.22-1.33 |
| peak of the 10 ms moving-average force, BW | 2.35-2.42 | | 1.51-1.62 |
| ensemble impact transient | 2.3-2.5 BW at 0-10 ms | | about 1.4 BW at 5-25 ms |
| weight-acceptance plateau, BW | 1.32-1.49 at 60-65 ms | | 1.24-1.29 at 85-105 ms |

The speed reduction happened before 20k; nothing changed between 20k and 50k.

**Why the foot still lands at about 0.6 m/s.**
- **No braking.** The policy does not brake inside the 5 cm band of `penalty_feet_landing_vel`.
  - It enters the band at 0.34-0.46 m/s, about the same as PPO's 0.43-0.48.
  - It keeps accelerating downward, at 1.9-3.4 m/s² against PPO's 5.7-7.4.
  - Only about 0.1% of touchdowns slow down in the band.
- **The penalty is small.** It costs -0.05 per second, 0.3% of the +16.3 per second of positive reward. The training log agrees.
  - The magnitudes in [`../foot_impact/README.md`](../foot_impact/README.md) are weight × raw value, before the reward manager's ×dt.
  - Ratios between terms are not affected by this.
- **Gait timing.** The foot lands at gait phase 0.66-0.70, when the `feet_phase` reference is still 58-68 mm high.
- **The body falls onto the leg.** At contact, the pelvis is moving down at 0.20-0.44 m/s.
  - FastSAC cut the sole's speed relative to the pelvis from 0.50 to 0.16-0.38 m/s.
  - It did not reduce the pelvis's own fall.
  - At vx 1.0, 75% of the sole's speed is the pelvis falling.
- **A slower landing should not cost reward.** A replay that brakes to 0.35 m/s in the band and lands 30-50 ms later improves both `feet_phase` and the landing term.
- **So the cause is probably the body dynamics.** The policy is most likely held back by the body dynamics, not by those two reward terms. That is an inference, not a measurement.

**How the foot meets the ground** (foot quaternion at the last control step before contact):
- vx 0.3: flat.
- vx 1.0: heel first, toe up by a median 3.8°.
- Backward: toe first, toe down 6.5°.
- Sideways and turning: slightly toe first, about 2.5°.

After an edge strike, the rest of the sole slaps down 10-25 ms later. That slap is the remaining 1.4 BW transient. The percentages per class depend on the flat threshold: the two analyses give 29% and 74% heel strikes at vx 0.6.

**Rough terrain** (50k, the run's terrain mix): the touchdown speed is the same as on the plane, 0.62 vs 0.61 m/s.
- **Single-sample peaks.** Peaks above 3 BW are more frequent: 8.4% vs 2.1% on the plane.
- **Step-downs.** These raise the contact speed from 0.59 m/s (level) to 0.72 m/s (steps of 2 cm or more).
- **Late contacts.** 28% of the peaks above 3 BW come after 15 ms, against 0.7% on the plane.
- **At matched contact speed**, the 20 ms moving-average force is identical on plane and terrain.

Figures:
- [`touchdown_speed.png`](touchdown_speed.png)
- [`touchdown_approach.png`](touchdown_approach.png)
- [`touchdown_force_profile.png`](touchdown_force_profile.png)
- [`touchdown_strike.png`](touchdown_strike.png)
- [`touchdown_rough.png`](touchdown_rough.png)

Full numbers: [`touchdown_report.txt`](touchdown_report.txt).

Two corrections to `touchdown_report.txt`:
- It says FastSAC has "no spike". In fact a transient of about 1.4 BW remains.
- Its argument that impulse is concentrated in one sample on rough terrain is circular. Taken over all touchdowns, plane and terrain are equal.

### Torque

The applied torque is measured at 200 Hz; the table gives p99 of |τ| / effort limit over nominal walking.

| joint (limit) | p99 usage | at the limit |
|---|---|---|
| waist roll (24 Nm) | 0.79-0.86 (19-21 Nm); 0.90 at vx 0.5 | never |
| waist pitch (24 Nm) | 0.38-0.51 (9-12 Nm) | never |
| knee (118 Nm) | at most 0.61 (72 Nm at vx -0.5); 0.69 at vx -1.0 | never |
| ankle pitch (36 Nm) | 0.87 at vx 1.0 (31 Nm) | 0.02% at vx 1.0 |
| hip roll (118 Nm) | at most 0.61 (vy -1.0) | never |
| hip pitch / yaw, ankle roll | 0.43 or less | 0.02% or less |
| wrist pitch / roll (2.2 Nm) | see below | 0-10% of physics steps |

**Waist roll works close to its limit.**
- Its PD target swings ±0.47 rad while the joint itself stays within ±0.12 rad, so the policy uses it like a torque source.
- Its tanh output reaches 0.96 of the action range, the closest of any joint.
- The real waist friction has not been identified (see [`../../../../src/holosoma/holosoma/data/robots/x2/README.md`](../../../../src/holosoma/holosoma/data/robots/x2/README.md)), so the 24 Nm margin is thin.

**After pushes of 1.5-2 m/s:**
- knee, ankle pitch and waist hit their limits for 0.1-8% of the following second;
- knee: 2.2-8.1%;
- ankle pitch: 0.3-2.9%.

**Wrist chatter.**
- **What happens.** In 39-49 of 224 joint instances per wrist joint, the PD torque flips sign on every physics step at the 2.2 Nm limit: a 100 Hz period-2 oscillation.
- **Where.** The joint-position error stays at about 0.03 rad. All other envs never reach the limit.
- **It latches.** Once on, it stays until reset. After pushes of 1-1.5 m/s it spreads from 5-12% to 50-73% of wrist joints.
- **Likely cause.** It is most likely a numerical artefact of the explicit 200 Hz PD on a very light joint, since a real motor driver closes this loop much faster. This is not proven: the estimated kd·dt/I is 1.65-1.74, below the stability bound of 2. A 400 Hz or 1 kHz physics run would settle it.
- **Ignore it as policy demand.** The wrist saturation numbers above are this chatter, not something the policy asks for.

Figure: [`extended/fig_torque_usage.png`](extended/fig_torque_usage.png).

### Joint limits

- **Hip roll** reaches its hard limit of ±0.235 rad about 5% of the time:
  - left at vy +0.5 and at yaw +1;
  - right at yaw -1.
  This may be what caps lateral speed; not checked.
- **Ankle roll** reaches ±0.262 rad at vy ±1, about 7% of the time past 95% of its range.
- **Knee** comes within 0.114 rad of its limit.
- **PD target.**
  - Ankle pitch: the target slightly exceeds its hard limit, by up to 0.023 rad at vx 1.0.
  - Knee: in the first 2 s after a spawn, the target exceeds its limit by up to 0.16 rad.
- **Waist pitch and roll** stay well inside their ranges.

### Gait, slip and base

- **Steps.** 1.00 steps per second per foot, set by the 1 Hz gait clock.
- **Stance.**
  - Stance fraction: 0.56-0.61.
  - Double support: 0.12-0.22.
  - No flight phase.
- **Swing clearance.** 7.2-8.6 cm, lower at higher speed.
- **Stride.** 0.28 / 0.49 / 0.70 m at vx 0.3 / 0.6 / 1.0.
- **Slip.** Negligible. The flat-foot part of a stance moves 0.4-0.8 mm. Most of the 0.5-2.9 mm sole-point path per stance comes from heel-off and roll-over.
- **Base.**
  - Height: 0.625-0.660 m.
  - Roll and pitch: within ±3.8° (p1-p99).
  - Standing: leans back 1.9° on average.
- **Action smoothness.**
  - Action rate: RMS 0.44-0.50 (walking).
  - Target content above 10 Hz: 0.3-0.7% while walking. The largest amplitude is 6-7 mrad, on the waist.
  - No tanh saturation.

Figure: [`extended/fig_gait_feet_base.png`](extended/fig_gait_feet_base.png).

### Standing

**Flat plane.**
- 31 of 32 envs never lose foot contact after 2 s. The other env (46.4 kg) shuffles once at 5.4-6.5 s and then stands 69/31.
- On average, the left foot carries 55.7% of the weight. The lighter foot never comes near zero load: median 0.44 BW, below 50 N only 0.1% of the time.
- The earlier "11.5 bounces per touchdown" was a counting artefact: 23 re-contacts divided by 2 touchdowns, and 17 of those 23 happen during the first 2 s of spawn settling.

**Rough terrain.** Standing is worse:
- 11 of 32 envs lose contact after 2 s;
- some step 0.26-0.57 m;
- the lighter foot's median load is 0.38 BW.

Figure: [`touchdown_stand.png`](touchdown_stand.png).

## Videos

Videos are in `videos/` and `extended/`. All are H.264 yuv420p at 50 fps, made from the same rollouts as the measurements. `videos/` is gitignored.

| file | content |
|---|---|
| `videos/model_0050000_overview_plane.mp4` | flat plane, real time, 42 s, 1280x720, tracking camera, command overlay |
| `videos/model_0050000_feet_plane.mp4` | low side close-up of the feet at vx 0.6 (video 0-16 s) and vx 1.0 (16-32 s), every 200 Hz physics step, 4x slow |
| `videos/model_0050000_overview_train.mp4` | same schedule on the training rough terrain (tile (4,7), rough, 2.5-7 cm) |
| `extended/x2_fastsac_50k_push_recovery.mp4` | 8 push events (walk and stand × 0.5 / 1 / 1.5 / 2 m/s), real time then 0.25x; a kinematic MuJoCo replay of the logged IsaacSim states, not a MuJoCo simulation |

The command schedule of the overview videos (video time = sim time):

| time (s) | command |
|---|---|
| 0-3 | stand |
| 3-7 | vx 0.3 |
| 7-11 | vx 0.6 |
| 11-16 | vx 1.0 |
| 16-19 | stand |
| 19-23 | vx -0.5 |
| 23-27 | vy +0.5 |
| 27-31 | vy -0.5 |
| 31-35 | yaw +1 |
| 35-39 | yaw -1 |
| 39-42 | stand |

Reading the videos:
- **Camera.** The overview camera offset is fixed in the world frame, so during the turns (31-39 s) the robot is seen from the side or back.
- **Overlays.** The burned-in sim time runs one frame (20 ms) ahead. The base-velocity line is a trailing 1 s mean.
- **Push video.** Its header says "random env", but the events were picked by a fixed rule.

## Deployment notes

**The ONNX file** (`model_0050000.onnx`):
- **Input / output.** `actor_obs` [1, 100] in, `action` [1, 29] out.
- **Built in.** It includes the observation normalizer and the tanh × joint-range action scaling.
- **Joint target.** `default + 0.25 × action`, with **0.25 for all 29 joints**.
- **Metadata.** It carries `dof_names`, `kp`, `kd`, `command_ranges` and `experiment_config`.
  - `experiment_config` holds `robot.control.action_scale = 0.25` and `action_scales_by_effort_limit_over_p_gain = false`.
  - There is no top-level `action_scale` key.
- **x2_deploy must use 0.25 for every joint.** The x2_lab formula `0.25 × effort / kp` must not be used: it would make the wrist scale about 9× smaller and the waist 0.15. This was not checked against x2_deploy itself, which is not in this repo.

**Other points:**
- The PD target can exceed the joint hard limits slightly, so the deploy side should clip.
- Waist roll runs at 80-90% of 24 Nm (p99), and hip roll uses its end stop when side-stepping or turning.
- The gait clock in eval is fixed: phase offset [0, -π], 1.0 Hz. How x2_deploy resets the phase when walking resumes after standing has not been checked.

## Not checked yet

Ordered by importance for sim2real:

1. **ONNX vs .pt parity** on logged observations. Also the deploy-side observation order and scales, the IMU frame (pelvis in sim), and the joint order.
2. **Closed-loop sim2sim in MuJoCo**, with `x2_ultra_29dof.xml` (same effort limits through `ctrlrange`), using the same command, sweep and push protocols.
3. **The nominal robot** without startup randomization. Is the heading drift, the left-load bias or the push asymmetry real?
4. **Factors training did not randomize:**
   - IMU noise and bias;
   - joint offsets;
   - latency of 2-3 steps;
   - low friction;
   - slopes;
   - payload.
5. **Start from rest and command transitions** (stand to walk, stopping from 1 m/s, reversals), with metrics.
6. **400 Hz / 1 kHz physics**, for the wrist chatter and to check that the impact metrics converge.
7. **Torque-speed envelope** against the motor curves, and continuous torque against the ratings (needs datasheets).
8. **Long runs** of several minutes, for drift.
9. **Other checkpoints** (10k-40k), before choosing which to deploy.

## Files and reproduction

| file | |
|---|---|
| [`measure_extended.py`](measure_extended.py) | rollouts with joint, torque (200 Hz), action, foot-orientation logging; modes: 7 commands, tracking sweep, pushes |
| [`analyze_extended.py`](analyze_extended.py) | torque, joint-limit, smoothness, slip, gait, strike, tracking and push analysis; output in `extended/analyze_extended.out`, `extended/extended_stats.json`, `extended/fig_*.png` |
| [`touchdown_events.py`](touchdown_events.py), [`touchdown_analysis.py`](touchdown_analysis.py) | CPU touchdown analysis of `../foot_impact/model_02200_foot_impact.npz` and `../foot_impact/fast_sac/*.npz`; output in `touchdown_report.txt`, `touchdown_summary.json`, `touchdown_*.png` |
| [`render_loco_video.py`](render_loco_video.py) | IsaacSim videos (holosoma video recorder, frames encoded with libx264) |
| [`check_video_motion.py`](check_video_motion.py) | checks that the ground slides in the commanded direction (direction only, not speed) |
| [`render_push_video.py`](render_push_video.py) | kinematic MuJoCo replay of logged push events |

**Disk use.** `extended/*.npz` take about 1.9 GB (380-570 MB each). They are not gitignored, so do not commit them.

**Concurrency.** Two IsaacSim processes started at the same moment can race on the shared URDF→USD cache (`data/robots/converted_rank0`), so stagger launches.

Measurements on the flat plane and training terrain (`../foot_impact/fast_sac/`):

```
source scripts/source_isaacsim_setup.sh
R=logs/hv-x2-manager/20261209_114145-x2_ultra_29dof_loco_fast_sac_seed1-locomotion
python validation/results/x2_loco/foot_impact/measure_foot_impact.py --checkpoint $R/model_0050000.pt --out validation/results/x2_loco/foot_impact/fast_sac/model_0050000_plane.npz
python validation/results/x2_loco/foot_impact/measure_foot_impact.py --checkpoint $R/model_0050000.pt --terrain train --out validation/results/x2_loco/foot_impact/fast_sac/model_0050000_train.npz
python validation/results/x2_loco/foot_impact/analyze_foot_impact.py validation/results/x2_loco/foot_impact/fast_sac/model_0050000_plane.npz --plot out.png
```

For the other scripts, see the usage line in each script's docstring.
