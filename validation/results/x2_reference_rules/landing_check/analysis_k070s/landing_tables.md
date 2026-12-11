## kick2_new_k070

- rollout `validation/results/x2_reference_rules/landing_check/rollouts/kick2_new_k070.npz`, reference `validation/results/x2_reference_rules/kick2_candidates/k070/fight1_subject3_frames_5000_5241_mj.npz`
- complete 62 / 64; failures end at clip frames [203, 411]
- body weight 412 N; touchdowns in total 611

| foot | clip frame (ref) | n (envs) | vertical speed m/s | ref | total speed m/s | sole tilt deg | ref | pitch / roll deg | sole spread cm | last 10 cm: mean / peak m/s (ref mean) | flat <= 5 deg | peak <= 0.5 m/s | peak force BW | bounce % (height cm) | pelvis ang. speed rad/s | PD demand knee / hip roll / hip pitch Nm | slide cm | fall within 0.5 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 34 (35) | 53 (52) | 0.32 (-0.00~0.49) | 0.23 | 1.55 (0.96~2.17) | 19.3 (12.9~25.4) | 24.7 | 18 / -6 | 6.1 (4.1~8.0) | 0.19 / 0.34 (0.10~0.52) (0.13) | 0 % | 87 % | 0.7 (0.5~1.5) | 6 % (0.0) | 1.3 (1.1~1.7) | 49 / 32 / 26 | 2.3 (1.1~4.8) | 0 % |
| R | 72 (-) | 32 (32) | 0.36 (0.19~0.54) | - | 1.38 (1.07~1.85) | 5.0 (2.5~8.5) | - | 4 / -2 | 1.6 (0.8~2.7) | 0.22 / 0.36 (0.21~0.57) (-) | 50 % | 81 % | 0.9 (0.4~2.0) | 56 % (0.1) | 1.5 (0.9~1.7) | 53 / 17 / 28 | 1.7 (0.9~3.6) | 0 % |
| L | 76 (-) | 29 (29) | 0.45 (0.28~0.78) | - | 1.18 (0.72~1.69) | 8.0 (4.8~12.3) | - | 6 / 4 | 2.3 (1.3~3.9) | 0.29 / 0.47 (0.32~0.78) (-) | 14 % | 52 % | 1.1 (0.6~2.6) | 76 % (10.3) | 2.3 (1.3~3.0) | 81 / 35 / 33 | 0.8 (0.2~2.1) | 0 % |
| L | 130 (136) | 87 (64) | 1.04 (0.27~2.40) | 0.40 | 1.32 (0.65~2.45) | 12.3 (3.6~20.3) | 0.0 | 1 / 11 | 2.7 (1.0~5.0) | 1.08 / 1.86 (0.28~2.57) (0.57) | 15 % | 21 % | 2.2 (0.9~4.2) | 77 % (1.3) | 2.7 (1.8~3.8) | 81 / 38 / 42 | 1.3 (0.4~3.3) | 0 % |
| R | 167 (168) | 74 (64) | 1.08 (0.71~1.35) | 0.45 | 1.33 (1.08~1.74) | 6.7 (3.0~14.3) | 0.0 | 3 / -5 | 1.7 (0.8~4.4) | 0.54 / 1.09 (0.72~1.36) (0.40) | 26 % | 4 % | 1.8 (0.8~3.3) | 36 % (1.2) | 2.7 (1.7~3.2) | 29 / 24 / 48 | 0.4 (0.1~2.9) | 0 % |
| L | 192 (197) | 27 (27) | 0.50 (0.32~0.85) | 0.22 | 2.17 (1.85~2.72) | 4.7 (1.6~9.0) | 11.7 | -3 / -2 | 1.4 (0.4~2.7) | 0.27 / 0.48 (0.27~0.79) (0.13) | 52 % | 52 % | 0.7 (0.4~1.2) | 41 % (0.6) | 2.0 (1.7~2.2) | 91 / 63 / 45 | 7.2 (2.8~11.4) | 4 % |
| L | 217 (197) | 29 (29) | 1.02 (0.61~1.30) | 0.22 | 2.25 (1.84~3.04) | 6.5 (3.7~14.1) | 11.7 | 4 / -3 | 1.7 (0.9~4.5) | 0.54 / 1.00 (0.58~1.30) (0.13) | 31 % | 7 % | 4.0 (2.4~4.8) | 10 % (0.0) | 2.5 (2.0~2.9) | 44 / 38 / 47 | 1.9 (0.7~3.2) | 0 % |
| R | 240 (252) | 62 (62) | 2.59 (1.61~4.17) | 0.28 | 4.41 (3.08~5.77) | 33.0 (19.4~50.1) | 0.0 | 24 / -22 | 9.1 (5.2~13.1) | 2.88 / 3.19 (2.42~4.40) (0.55) | 0 % | 0 % | 5.1 (3.1~7.6) | 13 % (0.1) | 2.3 (1.9~3.4) | 51 / 68 / 83 | 8.1 (2.8~13.5) | 0 % |
| R | 303 (303) | 27 (27) | 0.22 (0.00~0.55) | 0.53 | 1.06 (0.69~1.42) | 12.8 (9.8~15.0) | 25.4 | 1 / -12 | 2.4 (1.7~3.0) | 0.14 / 0.22 (0.05~0.54) (0.24) | 0 % | 85 % | 0.9 (0.6~1.1) | 0 % (0.0) | 1.3 (1.1~1.5) | 54 / 22 / 53 | 0.9 (0.2~3.2) | 0 % |
| R | 339 (-) | 61 (61) | 0.52 (0.29~0.78) | - | 1.69 (1.35~2.51) | 10.2 (6.7~15.9) | - | -8 / -6 | 3.1 (1.6~4.9) | 0.29 / 0.55 (0.31~0.79) (-) | 7 % | 43 % | 1.0 (0.7~1.2) | 0 % (0.0) | 1.4 (1.1~1.7) | 42 / 40 / 37 | 1.2 (0.6~2.6) | 0 % |
| R | 381 (382) | 63 (61) | 0.36 (0.18~0.70) | 0.22 | 1.00 (0.58~1.40) | 10.2 (6.6~12.7) | 9.7 | -6 / -7 | 2.7 (1.4~3.7) | 0.18 / 0.36 (0.18~0.70) (0.11) | 5 % | 73 % | 0.9 (0.7~1.5) | 2 % (0.0) | 1.5 (1.3~2.0) | 25 / 53 / 73 | 0.3 (0.1~1.6) | 0 % |

values: median (p10~p90) over the touchdowns of the group. Reference touchdowns: L f136 vz 0.40 tilt 0.0, f197 vz 0.22 tilt 11.7; R f15 vz 0.39 tilt 28.0, f35 vz 0.23 tilt 24.7, f168 vz 0.45 tilt 0.0, f252 vz 0.28 tilt 0.0, f303 vz 0.53 tilt 25.4, f382 vz 0.22 tilt 9.7

| stance | loaded time s | sole tilt p50 / p95 deg | time tilted > 5 deg | sole speed p95 m/s | time sliding > 0.2 m/s | short unloadings per 10 s |
|---|---|---|---|---|---|---|
| L | 548 | 0.0 / 8.2 | 12.1 % | 0.60 | 12.9 % | 16.2 |
| R | 519 | 0.1 / 13.3 | 18.5 % | 0.39 | 8.4 % | 8.0 |

PD torque demand against the effort limit (largest ratios; peak over the clip, median env / worst env; seconds above the limit, median env):

| joint | limit Nm | peak p50 | peak max | s above limit |
|---|---|---|---|---|
| left_wrist_roll_joint | 2 | 6 | 8 | 6.76 |
| left_wrist_pitch_joint | 2 | 6 | 9 | 4.13 |
| right_wrist_roll_joint | 2 | 6 | 14 | 6.55 |
| right_wrist_pitch_joint | 2 | 6 | 8 | 4.55 |
| left_knee_joint | 118 | 147 | 206 | 0.15 |
| left_ankle_roll_joint | 24 | 28 | 54 | 0.01 |
| right_ankle_pitch_joint | 36 | 38 | 49 | 0.03 |
| left_hip_roll_joint | 118 | 125 | 205 | 0.02 |

Non-foot contacts above 1 N inside the clip (self-contact included): right_wrist_roll_link: 59 envs, 6 steps, max 96 N, height p50 0.72 m (min 0.70); left_wrist_roll_link: 58 envs, 6 steps, max 267 N, height p50 0.61 m (min 0.51); torso_link: 39 envs, 2 steps, max 226 N, height p50 0.68 m (min 0.65); right_wrist_pitch_link: 22 envs, 1 steps, max 226 N, height p50 0.70 m (min 0.62); left_hip_yaw_link: 17 envs, 2 steps, max 267 N, height p50 0.49 m (min 0.43); right_hip_roll_link: 12 envs, 1 steps, max 296 N, height p50 0.56 m (min 0.54); left_wrist_pitch_link: 6 envs, 3 steps, max 99 N, height p50 0.56 m (min 0.53); left_hip_roll_link: 3 envs, 3 steps, max 60 N, height p50 0.61 m (min 0.60); right_elbow_link: 2 envs, 1 steps, max 296 N, height p50 0.66 m (min 0.63)

## kick2_posture_k070p

- rollout `validation/results/x2_reference_rules/landing_check/rollouts/kick2_posture_k070p.npz`, reference `validation/results/x2_reference_rules/kick2_candidates/k070p/fight1_subject3_frames_5000_5241_mj.npz`
- complete 63 / 64; failures end at clip frames [408]
- body weight 412 N; touchdowns in total 594

| foot | clip frame (ref) | n (envs) | vertical speed m/s | ref | total speed m/s | sole tilt deg | ref | pitch / roll deg | sole spread cm | last 10 cm: mean / peak m/s (ref mean) | flat <= 5 deg | peak <= 0.5 m/s | peak force BW | bounce % (height cm) | pelvis ang. speed rad/s | PD demand knee / hip roll / hip pitch Nm | slide cm | fall within 0.5 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 33 (35) | 44 (43) | 0.32 (-0.00~0.61) | 0.23 | 1.01 (0.75~1.41) | 12.3 (9.2~17.8) | 24.7 | 10 / -8 | 3.6 (2.8~5.4) | 0.15 / 0.32 (0.03~0.61) (0.13) | 2 % | 73 % | 1.6 (0.8~2.4) | 5 % (0.0) | 1.1 (0.9~1.5) | 52 / 24 / 30 | 0.9 (0.4~2.6) | 0 % |
| R | 73 (-) | 32 (32) | 0.24 (0.14~0.50) | - | 0.93 (0.50~1.36) | 8.2 (4.9~12.3) | - | 6 / -6 | 2.5 (1.3~3.8) | 0.13 / 0.25 (0.14~0.50) (-) | 12 % | 88 % | 1.0 (0.5~1.8) | 50 % (1.5) | 1.9 (1.6~2.3) | 62 / 19 / 42 | 1.0 (0.7~2.0) | 0 % |
| R | 93 (-) | 27 (27) | 0.56 (0.25~1.07) | - | 0.93 (0.41~1.36) | 5.4 (2.2~7.6) | - | 5 / -1 | 1.7 (0.5~2.4) | 0.33 / 0.56 (0.24~1.07) (-) | 44 % | 48 % | 2.2 (1.8~2.9) | 0 % (0.0) | 2.9 (2.6~3.6) | 70 / 70 / 36 | 0.4 (0.0~0.8) | 0 % |
| L | 128 (136) | 79 (64) | 1.43 (0.47~3.09) | 0.40 | 2.20 (1.18~3.47) | 10.3 (4.9~19.2) | 0.0 | -5 / 7 | 2.9 (1.1~6.0) | 1.45 / 2.23 (0.68~3.01) (0.57) | 11 % | 9 % | 3.8 (1.2~6.1) | 70 % (1.2) | 2.8 (1.7~3.8) | 61 / 47 / 43 | 4.1 (0.8~10.0) | 0 % |
| R | 128 (-) | 35 (34) | 1.12 (0.79~1.62) | - | 1.98 (1.28~3.00) | 4.5 (1.9~10.1) | - | 2 / -3 | 1.4 (0.4~2.6) | 0.69 / 1.14 (0.79~1.62) (-) | 51 % | 3 % | 3.6 (2.5~5.1) | 43 % (6.1) | 2.4 (1.7~3.3) | 119 / 49 / 43 | 0.5 (0.1~2.0) | 0 % |
| R | 166 (168) | 64 (64) | 1.00 (0.89~1.21) | 0.45 | 1.54 (1.21~2.00) | 9.5 (4.7~14.1) | 0.0 | -9 / -2 | 3.0 (1.5~4.5) | 0.52 / 1.02 (0.90~1.18) (0.40) | 12 % | 0 % | 2.4 (1.9~3.1) | 6 % (0.0) | 3.1 (1.9~3.6) | 60 / 26 / 28 | 0.3 (0.1~0.9) | 0 % |
| L | 193 (-) | 24 (24) | 0.51 (0.17~0.80) | - | 1.69 (1.35~2.18) | 3.5 (1.3~5.7) | - | -0 / -2 | 0.9 (0.3~1.7) | 0.22 / 0.42 (0.17~0.81) (-) | 75 % | 62 % | 0.8 (0.5~1.4) | 8 % (0.0) | 1.6 (1.5~1.9) | 76 / 54 / 36 | 2.8 (0.4~6.7) | 0 % |
| R | 240 (252) | 76 (64) | 2.02 (0.41~3.35) | 0.22 | 3.83 (0.80~5.07) | 20.4 (7.0~29.1) | 0.0 | 1 / -20 | 3.9 (2.0~5.0) | 2.33 / 2.57 (0.43~3.54) (0.52) | 7 % | 12 % | 4.7 (1.3~7.6) | 37 % (0.2) | 2.5 (1.8~3.0) | 56 / 42 / 54 | 1.4 (0.2~3.1) | 0 % |
| R | 303 (303) | 52 (52) | 0.41 (0.10~0.69) | 0.53 | 1.21 (0.90~1.78) | 7.4 (4.4~9.9) | 20.7 | -2 / -7 | 1.6 (0.8~2.6) | 0.20 / 0.41 (0.12~0.69) (0.25) | 19 % | 69 % | 1.3 (1.0~1.6) | 2 % (0.0) | 1.6 (1.3~1.8) | 30 / 28 / 54 | 0.6 (0.1~3.1) | 0 % |
| R | 342 (-) | 64 (64) | 0.95 (0.71~1.17) | - | 1.19 (0.96~1.51) | 8.0 (5.7~11.0) | - | -5 / -5 | 2.2 (1.2~3.3) | 0.54 / 0.94 (0.71~1.17) (-) | 3 % | 3 % | 1.7 (1.1~2.4) | 0 % (0.0) | 1.2 (0.8~1.5) | 43 / 65 / 25 | 0.2 (0.1~0.5) | 0 % |
| R | 382 (382) | 64 (64) | 0.81 (0.58~1.05) | 0.22 | 0.88 (0.70~1.22) | 7.4 (4.3~10.0) | 9.7 | 0 / -6 | 1.6 (1.0~2.6) | 0.43 / 0.81 (0.58~1.07) (0.11) | 16 % | 5 % | 1.7 (1.3~2.4) | 0 % (0.0) | 1.4 (1.0~1.7) | 22 / 40 / 64 | 0.2 (0.0~0.7) | 0 % |

values: median (p10~p90) over the touchdowns of the group. Reference touchdowns: L f136 vz 0.40 tilt 0.0; R f15 vz 0.39 tilt 28.0, f35 vz 0.23 tilt 24.7, f168 vz 0.45 tilt 0.0, f252 vz 0.22 tilt 0.0, f303 vz 0.53 tilt 20.7, f382 vz 0.22 tilt 9.7

| stance | loaded time s | sole tilt p50 / p95 deg | time tilted > 5 deg | sole speed p95 m/s | time sliding > 0.2 m/s | short unloadings per 10 s |
|---|---|---|---|---|---|---|
| L | 574 | 0.1 / 10.3 | 17.0 % | 0.70 | 13.7 % | 13.2 |
| R | 508 | 0.0 / 11.8 | 15.9 % | 0.23 | 5.7 % | 8.4 |

PD torque demand against the effort limit (largest ratios; peak over the clip, median env / worst env; seconds above the limit, median env):

| joint | limit Nm | peak p50 | peak max | s above limit |
|---|---|---|---|---|
| right_wrist_pitch_joint | 2 | 7 | 11 | 5.20 |
| left_wrist_roll_joint | 2 | 7 | 10 | 7.35 |
| left_wrist_pitch_joint | 2 | 7 | 8 | 3.97 |
| right_wrist_roll_joint | 2 | 6 | 8 | 6.56 |
| left_ankle_roll_joint | 24 | 28 | 39 | 0.01 |
| right_knee_joint | 118 | 131 | 283 | 0.04 |
| left_knee_joint | 118 | 130 | 182 | 0.06 |
| right_ankle_roll_joint | 24 | 26 | 69 | 0.01 |

Non-foot contacts above 1 N inside the clip (self-contact included): right_wrist_roll_link: 63 envs, 11 steps, max 87 N, height p50 0.71 m (min 0.63); left_wrist_roll_link: 61 envs, 10 steps, max 48 N, height p50 0.60 m (min 0.56); right_hip_roll_link: 31 envs, 2 steps, max 265 N, height p50 0.72 m (min 0.62); right_wrist_pitch_link: 22 envs, 1 steps, max 265 N, height p50 0.80 m (min 0.74); torso_link: 5 envs, 1 steps, max 22 N, height p50 0.73 m (min 0.71); left_hip_roll_link: 4 envs, 5 steps, max 100 N, height p50 0.60 m (min 0.56); left_wrist_pitch_link: 4 envs, 4 steps, max 100 N, height p50 0.61 m (min 0.58)

## kick2_step_k070s

- rollout `validation/results/x2_reference_rules/landing_check/rollouts/kick2_step_k070s.npz`, reference `validation/results/x2_reference_rules/kick2_candidates/k070s/fight1_subject3_frames_5000_5241_mj.npz`
- complete 62 / 64; failures end at clip frames [136, 258]
- body weight 413 N; touchdowns in total 622

| foot | clip frame (ref) | n (envs) | vertical speed m/s | ref | total speed m/s | sole tilt deg | ref | pitch / roll deg | sole spread cm | last 10 cm: mean / peak m/s (ref mean) | flat <= 5 deg | peak <= 0.5 m/s | peak force BW | bounce % (height cm) | pelvis ang. speed rad/s | PD demand knee / hip roll / hip pitch Nm | slide cm | fall within 0.5 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 33 (35) | 55 (55) | 0.35 (0.13~0.58) | 0.23 | 1.29 (0.66~1.80) | 11.1 (7.1~18.9) | 24.7 | 9 / -6 | 3.4 (2.0~5.9) | 0.18 / 0.38 (0.17~0.58) (0.13) | 5 % | 78 % | 1.0 (0.5~1.8) | 13 % (0.0) | 1.2 (0.9~1.5) | 58 / 29 / 29 | 1.4 (0.3~3.3) | 0 % |
| R | 74 (-) | 50 (50) | 0.40 (0.17~0.59) | - | 0.61 (0.34~1.04) | 5.7 (3.0~11.2) | - | -0 / -4 | 1.5 (0.6~3.4) | 0.21 / 0.41 (0.17~0.59) (-) | 36 % | 72 % | 1.0 (0.6~1.5) | 24 % (0.1) | 1.4 (1.1~1.9) | 64 / 21 / 56 | 0.7 (0.2~2.2) | 0 % |
| L | 127 (136) | 72 (64) | 1.58 (0.46~2.74) | 0.40 | 1.93 (0.84~3.13) | 10.9 (4.4~24.7) | 0.0 | 10 / 3 | 3.5 (1.0~7.8) | 1.87 / 2.17 (0.69~2.90) (0.57) | 18 % | 10 % | 4.7 (1.0~6.9) | 58 % (0.6) | 2.5 (1.6~3.6) | 81 / 39 / 36 | 1.2 (0.3~2.7) | 1 % |
| R | 166 (168) | 74 (63) | 1.05 (0.27~1.40) | 0.45 | 1.21 (0.87~1.63) | 3.9 (1.3~8.3) | 0.0 | 1 / 0 | 1.1 (0.3~2.4) | 0.53 / 1.07 (0.31~1.39) (0.37) | 62 % | 14 % | 2.3 (0.7~3.9) | 49 % (0.6) | 3.7 (1.4~4.4) | 28 / 28 / 39 | 2.5 (0.2~7.7) | 0 % |
| L | 189 (194) | 43 (36) | 0.33 (0.18~0.73) | 0.30 | 1.51 (0.98~2.11) | 4.5 (2.9~7.1) | 0.0 | 2 / -3 | 1.1 (0.7~2.1) | 0.19 / 0.35 (0.18~0.74) (0.30) | 63 % | 72 % | 1.2 (0.5~1.7) | 53 % (0.2) | 1.8 (1.3~2.3) | 61 / 36 / 32 | 2.6 (1.0~6.3) | 0 % |
| R | 244 (252) | 86 (62) | 1.18 (0.15~1.76) | 0.22 | 1.76 (0.65~3.44) | 6.5 (3.1~13.3) | 0.0 | 2 / -5 | 1.7 (0.7~3.9) | 1.23 / 1.54 (0.15~2.35) (0.52) | 31 % | 20 % | 2.2 (1.1~4.3) | 51 % (0.5) | 2.4 (1.0~3.2) | 37 / 31 / 28 | 1.1 (0.2~3.2) | 0 % |
| L | 285 (-) | 23 (23) | 0.23 (0.09~0.49) | - | 0.60 (0.31~0.85) | 6.2 (3.7~9.2) | - | -1 / 5 | 1.4 (0.8~2.3) | 0.11 / 0.24 (0.09~0.49) (-) | 35 % | 87 % | 0.9 (0.7~1.4) | 0 % (0.0) | 1.4 (1.1~1.7) | 79 / 84 / 34 | 0.5 (0.3~1.1) | 0 % |
| R | 303 (303) | 56 (56) | 0.44 (0.17~0.70) | 0.53 | 1.18 (0.81~1.71) | 8.1 (4.8~11.7) | 20.7 | -3 / -6 | 1.9 (0.9~3.3) | 0.19 / 0.43 (0.17~0.63) (0.25) | 12 % | 59 % | 1.3 (1.0~1.7) | 2 % (0.0) | 1.6 (1.4~1.8) | 31 / 28 / 57 | 0.6 (0.1~3.7) | 0 % |
| R | 338 (-) | 53 (53) | 0.52 (0.08~1.09) | - | 1.14 (0.89~1.76) | 3.2 (1.1~11.0) | - | -1 / 0 | 0.9 (0.3~3.5) | 0.26 / 0.52 (0.08~1.09) (-) | 72 % | 47 % | 1.2 (0.8~2.0) | 0 % (0.0) | 1.6 (1.4~2.2) | 36 / 55 / 33 | 0.7 (0.1~2.0) | 0 % |
| R | 380 (382) | 60 (60) | 0.46 (0.18~0.69) | 0.22 | 1.12 (0.76~1.68) | 3.8 (1.9~5.9) | 9.7 | -3 / 0 | 1.1 (0.4~1.9) | 0.22 / 0.46 (0.18~0.68) (0.11) | 80 % | 58 % | 1.7 (1.2~2.6) | 0 % (0.0) | 1.9 (1.5~2.3) | 23 / 44 / 68 | 0.6 (0.1~2.0) | 0 % |

values: median (p10~p90) over the touchdowns of the group. Reference touchdowns: L f136 vz 0.40 tilt 0.0, f194 vz 0.30 tilt 0.0; R f15 vz 0.39 tilt 28.0, f35 vz 0.23 tilt 24.7, f168 vz 0.45 tilt 0.0, f252 vz 0.22 tilt 0.0, f303 vz 0.53 tilt 20.7, f382 vz 0.22 tilt 9.7

| stance | loaded time s | sole tilt p50 / p95 deg | time tilted > 5 deg | sole speed p95 m/s | time sliding > 0.2 m/s | short unloadings per 10 s |
|---|---|---|---|---|---|---|
| L | 555 | 0.0 / 10.5 | 14.1 % | 0.59 | 12.0 % | 13.6 |
| R | 502 | 0.0 / 6.5 | 8.0 % | 0.22 | 5.5 % | 6.6 |

PD torque demand against the effort limit (largest ratios; peak over the clip, median env / worst env; seconds above the limit, median env):

| joint | limit Nm | peak p50 | peak max | s above limit |
|---|---|---|---|---|
| right_wrist_roll_joint | 2 | 7 | 10 | 7.03 |
| right_wrist_pitch_joint | 2 | 6 | 9 | 4.59 |
| left_wrist_roll_joint | 2 | 6 | 9 | 6.92 |
| left_wrist_pitch_joint | 2 | 6 | 7 | 3.92 |
| left_knee_joint | 118 | 133 | 186 | 0.04 |
| left_ankle_pitch_joint | 36 | 37 | 55 | 0.01 |
| right_ankle_pitch_joint | 36 | 34 | 50 | 0.00 |
| left_ankle_roll_joint | 24 | 23 | 52 | 0.00 |

Non-foot contacts above 1 N inside the clip (self-contact included): torso_link: 23 envs, 2 steps, max 69 N, height p50 0.75 m (min 0.73); right_wrist_roll_link: 22 envs, 2 steps, max 69 N, height p50 0.92 m (min 0.81); right_wrist_pitch_link: 18 envs, 1 steps, max 282 N, height p50 0.71 m (min 0.48); right_hip_roll_link: 17 envs, 1 steps, max 282 N, height p50 0.62 m (min 0.42); left_hip_roll_link: 3 envs, 1 steps, max 147 N, height p50 0.62 m (min 0.61); left_wrist_pitch_link: 2 envs, 2 steps, max 147 N, height p50 0.57 m (min 0.56); left_hip_yaw_link: 1 envs, 1 steps, max 153 N, height p50 0.53 m (min 0.53); left_wrist_roll_link: 1 envs, 2 steps, max 153 N, height p50 0.78 m (min 0.72)
