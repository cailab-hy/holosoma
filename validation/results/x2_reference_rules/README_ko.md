# X2 Ultra 레퍼런스 (공통 규칙) — 확정본 안내

2026-12-11에 세 모션의 레퍼런스·teacher·데이터셋을 확정하고 이름을 전부 기본 이름으로 되돌렸다. 버전 꼬리표(`rules1210`, `k070s`, `e48` 등)는 더 쓰지 않는다.

## 확정본이 있는 곳

| 모션 | 레퍼런스 (기본 클립 경로, `src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/`) | md5 | 빌드 폴더 | 프리셋 (`exp:`) | 데이터셋 (`offline_data/`) |
|---|---|---|---|---|---|
| kick2 | `fight1_subject3_frames_5000_5241_mj.npz` | 29f20bba4f03a2d4cb2210bd5a70defd (2026-12-26부터 1.15배, 409프레임; 그 전 k070s 746b76f2, 402프레임) | `kick2_g1like/round10_harder/build/k1flat_r/` | `x2-ultra-29dof-wbt-lafan-kick2-fast-sac-episode-data` | `x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5` |
| dance1 | `dance1_subject3_frames_172_412_mj.npz` | c59fb8b5a59394eaa2688357ac87077f | `dance1/` | `x2-ultra-29dof-wbt-lafan-dance1-fast-sac-episode-data` | `x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5` |
| largebox | `sub3_largebox_003_mj.npz` | 893cff69098455b04cc2bc40a1e6ae60 (2026-12-21부터 lb_fwd_lw3; 그 전 d0a6bee8) | `largebox_g1like/lb_fwd_lw3/` | `x2-ultra-29dof-wbt-fast-sac-episode-data` | `x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5` |

- teacher run: `logs/WholeBodyTracking/<시각>-<프리셋 이름>_seed1-locomotion` (kick2 `20261225_185329` (2026-12-26부터; 그 전 k070s `20261211_010252`, 이름에 `k070s_s1`), largebox `20261218_193620` (2026-12-21부터, lb_fwd_lw3 s1; 그 전 `20261210_065056`), dance1 `20261210_073643`).
- 정책 묶음(sim2real용): `logs/teacher/{kick2,largebox,dance1,loco}/`. kick2는 실물용 k070s 그대로다(새 기본의 teacher는 킥 2 착지 1.8 m/s · 21°로 기준을 넘어 실물에 올리지 않는다).
- **kick2 k070s(2026-12-11–12-26의 기본):** 레퍼런스 `kick2/fight1_subject3_frames_5000_5241_mj.npz`(746b76f2), 데이터 `..._lafan_kick2_fastsac_1m_episode_env256_k070s_s1_dataset.h5`, 오프라인 run 31개는 이름에 `k070s`. 실물용 정책과 비교용으로 남겼다. 바꾼 내용과 도구: `kick2_default_20261226/`.
- 리타겟 원본(규칙 적용 전): `originals/` (kick2 d6ccd4ff, dance1 7cb4027c, largebox 492e9c44).

## 프리셋에 들어간 확정 설정 (CLI 덮어쓰기 없이 기본값)

- 세 모션의 FastSAC·오프라인 프리셋: 허리 pitch/roll 토크 한계 48 Nm (`config_values/wbt/x2/teacher_robot.py`). kp/kd와 보행 프리셋(24 Nm)은 그대로다.
- largebox만: 허리 pitch PD 목표 범위 ±0.64 rad, 손 접촉 페널티(손목 예외 제거, 가중치 −3.0) (`config_values/wbt/x2/reward.py`의 `x2_ultra_29dof_wbt_fast_sac_reward`).
- 세 프리셋의 설정은 확정 run의 저장 설정과 이름·경로·seed 말고는 같다 (2026-12-11 전 항목 비교).

## 다시 수집·학습할 때

- 수집: `MOTIONS="kick2" bash validation/optional/x2_wbt_fastsac_collect.sh` (기본 이름으로 저장한다. 이미 있으면 건너뛰고, `FORCE=1`이면 덮어쓴다).
- 오프라인: `validation/optional/x2_wbt_offline*.sh`, `x2_wbt_sweep.sh` (`validation/common.sh`의 `X2_H5`, `X2_KICK2_H5`, `X2_DANCE1_H5` = 위 데이터셋).
- 착지 측정: `bash landing_check/run_rollouts.sh` (기본 이름의 최신 run을 찾는다) → `landing_check/rollouts/{largebox,dance1}.npz`, kick2는 `kick2_k1flat115r_s1.npz`(`kick2.npz`는 실물용 k070s teacher의 것으로 남긴다).

## 레퍼런스를 만든 순서

| 모션 | 순서 |
|---|---|
| kick2 | `originals/` → 오른 무릎 속도 한계의 90% (`scripts/limit_wbt_motion_joint_velocity.py`, 결과 `../x2_kick2_reference_fix/…vlim90.npz`) → 킥1 뒤 지지발 미끄러짐 0.4배·킥2 높이 0.85배 (`../x2_kick2_saturation/refB/build_refB_reference.py --slide-scale 0.4 --kick2-ratio 0.85`, `kick2_inputs/…k085.npz`) → 킥2 자세 수정 (`kick2_posture/build_kick2_posture.py --kick 203 253`) → 킥2 직전 걸음 수정 (`kick2_posture/build_kick2_prestep.py`, 공통 규칙과 네 번 번갈아) → 공통 규칙 (`run_rules.sh`) = k070s. 2026-12-26부터는 여기에 킥 1을 1.15배 빠르게, 팔을 몸에서 5 cm 띄우고, 킥 2 하강을 일찍 평평하게, 착지 직전 속도를 규칙(0.5 m/s) 안으로 (`kick2_g1like/round10_harder/build/k1flat_r/`, 클립 `clips/k1flat115r/`) |
| dance1 | `originals/` → 공통 규칙 |
| largebox | `originals/` → 공통 규칙 + 운반 걸음 평평한 착지·숙임 구간 무게중심 보정 옵션 (`largebox/build.log`의 명령). 2026-12-21부터는 lb_fwd_lw3: `originals/` → G1 숙임 깊이(lb_g1lean) → 공통 규칙 `--com-margin 0`(무게중심 보정 없음) → 유지 손목 −3 cm(lb_com0_lw3) → 숙임 구간 골반을 발목 한계까지 앞으로 (`largebox_g1like/lb_fwd_lw3/README_ko.md`) |

- 명령 전체는 각 빌드 폴더의 `build.log`, kick2는 `kick2_posture/build_commands.md`와 `build_prestep.log`에 있다. 로그 안의 경로는 정리 전 이름(`kick2_vlim90_slide40_k085_posture_step/`, `largebox/rules_orig_depth/`, `final_20261210/`, `kick2_candidates/k070s/`)으로 적혀 있다.
- 공통 규칙 도구: `apply_reference_rules.py`, `run_rules.sh NAME IN.npz`, 점검 `check_reference_rules.py`·`check_reference_smoothness.py`, 측정 `measure_reference_feet.py`, 영상 `render_reference_compare.py`.

## 문서

- kick2 자세·걸음 수정과 teacher 결과: `kick2_posture/README_ko.md` (문서 안의 `k070`, `k070p`, `k070s`는 후보 이름이고, `k070s`가 2026-12-26까지의 확정본이자 실물용이다)
- 착지 점검: `landing_check/README_ko.md`
- G1 대 X2 데이터셋 비교(12/10 기준, kick2는 `k070` 데이터): `g1_compare_20261210/README_ko.md`
- 비교 영상: `videos/` (`*_orig_vs_rules.mp4`, kick2 수정 두 단계, largebox 12/9 레퍼런스 대 확정본)

## 2026-12-11 정리에서 치운 것

탈락한 후보와 예전 결과는 지우지 않고 `/home/cai/holosoma_trash/cleanup_20261211/`로 옮겼다 (`MANIFEST.txt`에 목록).

- 데이터셋: 확정 3개와 보행 데이터셋을 뺀 X2 데이터셋 14개와 예전 dance1 데이터의 가중치 파일 2개
- run 로그: 확정 3개와 보행 FastSAC를 뺀 X2 run 폴더 31개, PPO 보행 run, `logs/notion_upload`, `logs/teacher_eval`
- 레퍼런스: kick2 후보(`k060`, `k070`, `k070p`, 83 cm, refB 계열), largebox 후보(cap20/22/24, cap35, thighs, orig_fixed, rules_w48 계열)와 그 빌드 폴더·영상
- 착지 점검: 확정 외 teacher의 롤아웃 원자료 (표와 문서는 남겼다)
- 스크립트: 파일럿 수집 스크립트 6개, `x2_wbt_rules_refs_collect.sh`, `x2_loco_ppo.sh`
- 건드리지 않은 것: G1 데이터셋과 G1 run 전부, X2 kp/kd
