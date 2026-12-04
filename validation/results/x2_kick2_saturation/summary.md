# X2 kick2: why the dataset is worse than G1 (2026-11-20)

Commanded PD torque from the episode datasets: tau = kp*(a - q_rel) - kd*qd (action scale 1, target = default + a),
q_rel / qd from critic_observations (sorted term order; layout verified: obs.actions[t+1] == actions[t] exactly).
Script: pd_saturation.py. "late" = last 30% of the collection run.

| data | joint | kp | limit (Nm) | saturation band (limit/kp) | saturated, late | 10 steps before failure | successful episodes |
|---|---|---|---|---|---|---|---|
| G1 kick2 | waist roll/pitch | 28.5 | 50 | 1.75 rad | 0% | 0% | 0% |
| X2 kick2 | waist pitch | 200 | 24 | 0.12 rad | 48.6% | 56.2% | 51.5% |
| X2 kick2 | waist roll | 200 | 24 | 0.12 rad | 60.5% | 74.7% | 57.3% |
| X2 dance1 | waist pitch / roll | 200 | 24 | 0.12 rad | 56.7% / 61.2% | 63.2% / 69.2% | 53.8% / 61.1% |
| X2 largebox | waist pitch / roll | 200 | 24 | 0.12 rad | 65.3% / 59.8% | 71.3% / 65.4% | 61.6% / 59.6% |
| X2 (all) | wrist pitch / roll | 20 | 2.2 | 0.11 rad | ~77% | ~77% | ~77% |
| G1 kick2 | wrist pitch / yaw | 14.3 / 16.8 | 5 | ~0.3 rad | ~15% | ~17% | ~15% |

X2 kick2 waist-roll saturation by phase bin (late, %): 55 55 55 56 61 62 | 67 71 69 64 79 78 | 54 56 64 58 52 54 56 58
(bins 6-11 = the two kicks).

Policy jitter is the same on both robots (step-to-step |delta a| p50 0.11-0.13 rad, p90 0.28-0.36 rad), so on X2
one jitter step of the waist target commands kp*0.12 = 24 Nm, the whole budget. The saturation is structural
(gain / torque-limit ratio), present in calm standing and in successful episodes; the kicks add to it
(waist roll: +17 pp before failures vs successful episodes).

Reference demand (contract-free inverse dynamics, prepend_check.py and the inline torque check): G1 kick2 needs at
most 44 Nm at the waist (limit 50, 0 frames over); X2 kick2 exceeds 24 Nm in 141 (roll) / 113 (pitch) of 402
frames, X2 dance1 / largebox in 65/186 and 60/196 frames. Clip geometry (crouch 0.84 vs 0.88 of the straight-leg
pelvis height, prepend lerp error 4 cm) is comparable to G1.
