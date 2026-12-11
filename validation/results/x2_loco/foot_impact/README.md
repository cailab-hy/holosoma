# X2 loco PPO: do the feet stomp?

Run: `logs/hv-x2-manager/20261209_085722-x2_ultra_29dof_loco_ppo_seed1-locomotion`. This is the preset `exp:x2-ultra-29dof` with the current soft gains, started 2026-12-09 17:57 for 25000 iterations.

Short answer: **yes, it stomps.**

- The sole is still moving down at about 0.85–0.9 m/s when it touches the ground. That is 70% of the speed of a free fall from the 8 cm swing apex.
- The foot lands flat (about 1° tilt), so the whole sole slaps the ground at once.
- The lower leg (about 5 kg) is stopped within 10 ms. The excess impulse is about 4 N·s.
- This holds for every walking command.

The "3 BW" single-sample peak is a simulator number. It scales with 1/dt, so do not quote it as the force. See "What the numbers mean" below.

## Setup

[`measure_foot_impact.py`](measure_foot_impact.py) runs on the GPU in IsaacSim, about 1.5 minutes per checkpoint.

- **Config.** It loads the run's own eval config, then changes four things:
  - Terrain is a flat plane. Training uses 60% rough, 20% flat and 20% low obstacles.
  - `contact_sensor_history_length` is 4, equal to `control_decimation`, so all four 200 Hz physics steps of each control step are read. The run itself keeps only 3.
  - The run is headless.
  - There are 7 command blocks of 32 envs each. Commands are overwritten before every control step.
- **Randomization.** Pushes are off, as they always are during eval. Startup randomization stays as in training: base mass −1.25 to +3.75 kg, link mass ×0.9 to ×1.2, base CoM ±5 cm, friction, and kp/kd ±10%. Total mass is 40.9 to 47.2 kg (mean 44.0). Forces are divided by each env's own weight.
- **Episode.** Each episode lasts 1000 control steps (20 s). The first 2 s are dropped. Envs that fell (any done) are dropped and counted in the `fell` column.

[`analyze_foot_impact.py`](analyze_foot_impact.py) analyses the output.

- **Signal.** Fz is the vertical contact force on each `ankle_roll_link`, at 200 Hz.
- **Contact and touchdown.** A foot is in contact when Fz > 20 N. A touchdown is a rise above 20 N after at least 80 ms below it.
- **peak60.** The largest Fz in the first 60 ms after touchdown, in BW.
- **vz_td.** The vertical velocity of `foot_contact_point` (the sole point) at the last control step before contact.
- **apex.** The highest point of the swing, measured above the stance height.

## Results

### Iteration 2200

| cmd | envs (fell) | tracked vx / vy / wz | vz_td median / p10 (m/s) | mean Fz 20 / 40 ms (BW) | excess impulse (N·s) | stopped mass (kg) | 5 ms peak median / p90 (BW) | apex (cm) |
|---|---|---|---|---|---|---|---|---|
| stand | 31 (1) | – | no steps; support 1.00 BW | | | | | |
| vx 0.3 | 29 (3) | 0.22 / 0 / 0 | −0.83 / −0.99 | 1.80 / 1.54 | 4.3 | 5.0 | 3.13 / 3.96 | 7.9 |
| vx 0.6 | 31 (1) | 0.30 / 0 / 0 | −0.84 / −1.03 | 1.78 / 1.54 | 3.9 | 4.6 | 2.90 / 3.78 | 7.8 |
| vx 1.0 | 32 (0) | 0.40 / 0 / 0 | −0.87 / −1.12 | 1.83 / 1.61 | 3.7 | 4.2 | 2.85 / 3.73 | 7.7 |
| vx −0.5 | 32 (0) | −0.05 / 0 / 0 | −0.78 / −0.96 | 1.66 / 1.41 | 4.0 | 5.2 | 3.38 / 4.05 | 8.2 |
| vy 0.5 | 31 (1) | 0.12 / 0.06 / 0 | −0.81 / −1.02 | 1.72 / 1.48 | 3.9 | 4.8 | 3.10 / 3.85 | 8.1 |
| yaw 1.0 | 31 (1) | 0.09 / −0.03 / 0.92 | −0.81 / −1.00 | 1.76 / 1.52 | 4.0 | 4.8 | 3.27 / 4.10 | 8.2 |

**How the columns are defined.**

- **Excess impulse:** the impulse of the first 15 ms above the weight-acceptance plateau, which is the median Fz 20–60 ms after onset. An independent re-analysis, with its own event split and windows, got 4.2–5.1 N·s.
- **Stopped mass:** the excess impulse divided by the touchdown speed. It is 4–6 kg, between foot plus shank (3.3 kg) and the whole leg (8.3 kg).
- **Tracking:** still poor at this checkpoint, about 9% into training. A command of vx 1.0 gives 0.40 m/s, so the result covers about 0 to 0.4 m/s of actual forward speed.
- **"fell":** all of these envs failed 0.2–0.8 s after the spawn, while settling. None fell while walking.

### Checks

These were made by an independent re-analysis and a review of the measurement code (workflow `wf_2d8fcb34-1f0`):

- **Force scale.** The total Fz of both feet averages 1.0000 BW in every block, Fz is never negative, and there is no contact chatter (1 bounce in 6879 touchdowns). The results do not change for contact thresholds of 2–50 N.
- **Sensor timing.** `net_forces_w_history[:, 0]` is the newest sample, so `.flip(1)` gives time order. The sensor updates every 200 Hz physics step.
- **Bodies and data.** The right bodies are read: 7 sole capsules on `ankle_roll_link`. Self-collision did not contaminate the data.
- **Commands.** The override reaches the policy: yaw is tracked at 0.92 rad/s.
- **Swing.** The sole speeds up until contact: the median vz over the last 8 control steps is −0.14 → −0.82 m/s. The last sample is taken about 12 mm above the ground, so the true contact speed is about 0.9 m/s.
- **Body.** It is partly falling onto the landing leg. The total GRF over the 20 ms before touchdown is 0.53–0.63 BW, and pelvis vz is about −0.3 m/s.

### What the numbers mean

**The 5 ms peak is not a force.** PhysX contact here is rigid (restitution 0, TGS solver, 200 Hz). The touchdown impulse therefore lands in one or two physics steps, split roughly uniformly between them. The single-sample peak then depends on dt (×2 at 400 Hz, ×5 at 1 kHz) and on where the impact falls on the 5 ms grid. It correlates with touchdown speed at only 0.12.

**What carries over to hardware.** The touchdown speed, the impulse and the windowed mean force do not depend on dt. With 10–20 ms of sole and structure compliance, the same impulse would give a peak of roughly 1.8–3.5 BW on hardware.

**Human reference.** The human walking first peak (1.1–1.3 BW) is a whole-body loading peak. It compares with the 1.3–1.4 BW weight-acceptance plateau here, not with the spike. The plateau is close to human levels. The problem is the fast, flat sole strike on top of it.

**Iteration 1000 is not directly comparable.** There, the foot lands tilted on an edge (6.5° median tilt) and slaps flat 15–45 ms later. By iteration 2200, with the `penalty_feet_ori` curriculum at full scale (penalty scale 1.0 since about iteration 2000), it lands flat and the whole impulse arrives in 10 ms. The touchdown speed rose from 0.59–0.81 to 0.78–0.87 m/s, so nothing suggests the stomping goes away with more training.

![force trace and touchdown peaks](model_02200_foot_impact.png)

### Why

The X2 reward is the G1 loco reward ported unchanged. holosoma's `g1_29dof_loco` has the same terms, so the G1 port most likely stomps in the same way (not measured).

1. **There is no impact term.** The reward has no contact-force, impact-velocity, foot-velocity, air-time or torque term. MuJoCo Playground's G1 joystick reward does have one: `contact_force` −0.01 per N above 500 N, about 1.46 BW. holosoma dropped it.

2. **The `feet_phase` reference has no stance phase.** `_expected_foot_height` (Playground `get_rz`) is a single Bézier bump over the whole gait cycle. The two feet are in antiphase, so their reference heights always sum to 9 cm, and neither foot is ever meant to rest.
   - The policy stands about 55% of the cycle. It touches down at x ≈ 0.70, when the reference is still at 5.3–5.8 cm and descending, and lifts off at x ≈ 0.26.
   - Keeping the foot high and then dropping it is therefore reward-optimal. In a CPU replay, replacing the last 5 steps before contact with a zero-speed landing at the same touchdown time lowers the `feet_phase` reward by 0.47 per touchdown (p90 1.08).
   - With weight 5 and sigma 0.008 this term is strong: 2.5× its weight relative to velocity tracking in Playground.

3. **The run reads only 3 of 4 substeps.** `contact_sensor_history_length` is 3 with decimation 4. Any force penalty built on `contact_forces_history` would miss the first substep of each control step, and about 30% of the spikes above 2 BW fall there.

### Proposed fix (not applied)

The design and code sketches are in [`proposed_reward_terms.py`](proposed_reward_terms.py), which is not wired into the repo. Their magnitudes were checked by replaying the iteration-2200 data on CPU.

- **A. `penalty_feet_landing_vel`, weight −5, the main signal.** Cost = Σ_feet clip(1 − h/0.05, 0, 1) · max(−vz − 0.2, 0)².
  - h is the sole height and vz the sole's vertical velocity.
  - It is dense and does not depend on dt.
  - At the current behaviour it costs about −2.4 per touchdown and about −0.1 per step, against roughly +7.4 per step of positive reward.
- **B. `penalty_feet_contact_force`, weight −0.005 per N, a safety net.**
  - It penalises the largest |Fz| over the substeps above 1.5 BW (647 N), capped at 1500 N.
  - It needs `contact_sensor_history_length = 4` in the X2 loco experiment.
  - It costs about −3.7 per touchdown.
- **Both** take the `penalty_curriculum` tag, and `feet_phase` stays unchanged, so the rest remains a clean G1 port.
- **Acceptance:**
  - On this flat-plane measurement, median vz_td ≤ 0.35–0.4 m/s.
  - Apex 7–8 cm.
  - Tracking and fall rate no worse than this run at the same iteration.
- **Fallback.** If the terms fight `feet_phase` (shorter stance, shuffling), replace `feet_phase` with a stance-plateau reference (stance ratio 0.55, also tracking the reference vertical speed) plus A.

All costs in this section are weight × raw value per step. The reward manager multiplies every term by dt (0.02), so the absolute values are 50× smaller, but the ratios between terms are the same.

## FastSAC follow-up (2026-12-10)

A and B were applied in the FastSAC preset `exp:x2-ultra-29dof-fast-sac` and trained for 50k iterations. The full evaluation is in [`../fast_sac_eval/README.md`](../fast_sac_eval/README.md).

The touchdown improved, but the acceptance target is not met:

| | PPO 2200 | FastSAC 50k |
|---|---|---|
| sole speed at contact (median) | 0.84-0.95 m/s | 0.55-0.65 m/s |
| 20 ms-average peak force | 1.74-1.88 BW | 1.22-1.33 BW |

- The foot does not brake inside the 5 cm band. The landing penalty is only 0.3% of the positive reward.
- [`measure_foot_impact.py`](measure_foot_impact.py) now also takes FastSAC checkpoints and `--terrain train`. The raw data is in `fast_sac/`.

## Reproduce

```
source scripts/source_isaacsim_setup.sh
python validation/results/x2_loco/foot_impact/measure_foot_impact.py --checkpoint logs/hv-x2-manager/<run>/model_02200.pt
python validation/results/x2_loco/foot_impact/analyze_foot_impact.py validation/results/x2_loco/foot_impact/model_02200_foot_impact.npz --plot out.png
```
