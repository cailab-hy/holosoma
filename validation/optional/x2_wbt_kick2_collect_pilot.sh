#!/usr/bin/env bash
# X2 Ultra kick2 FastSAC episode-data collection pilots (x2_wbt_fastsac_collect.sh with one change each), written to
# separate datasets so the default kick2 dataset is untouched (validation/results/x2_kick2_saturation/leg_analysis.md).
#   PILOT=refA        reference: smaller second kick (apex 0.82 -> 0.62 m), left knee / ankle rolls pulled off their stops
#                     (validation/results/x2_kick2_saturation/pilotA/build_pilotA_reference.py)
#   PILOT=nofriction  diagnostic: all joint friction (static, dynamic, viscous) set to 0, like the G1 model
#   PILOT=refB        reference: stance-foot slide after kick 1 scaled to 0.4 (0.29 -> 0.12 m) and the second kick
#                     lowered (apex 0.82 -> 0.62 m) (validation/results/x2_kick2_saturation/refB/build_refB_reference.py)
#   PILOT=seed2       the unchanged collection with seed 2, to measure run-to-run noise
#   PILOT=k2only      reference: only the second kick lowered as in refB (frames 204-246), everything else unchanged
#                     (validation/results/x2_kick2_saturation/k2only, build_refB_reference.py --slide-scale 1.0)
#   PILOT=refA bash validation/optional/x2_wbt_kick2_collect_pilot.sh
set -euo pipefail
ENTRY="${ENTRY:-src/holosoma/holosoma/train_agent.py}"
FINAL_STEP="${FINAL_STEP:-10000}"
SEEDS="${SEEDS:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
PILOT="${PILOT:?set PILOT=refA or nofriction}"
ITERATIONS="${ITERATIONS:-${FINAL_STEP}}"
zeros="[$(printf '0.0,%.0s' $(seq 28))0.0]"   # list options take one "[...]" argument (TYRO_CONIFG)
case "${PILOT}" in
  refA)       extra=(--command.setup-terms.motion-command.params.motion-config.motion-file
                     "${HOLOSOMA_ROOT}/validation/results/x2_kick2_saturation/pilotA/fight1_subject3_frames_5000_5241_mj.npz") ;;
  nofriction) extra=(--robot.dof-joint-friction-list "${zeros}" --robot.dof-joint-dynamic-friction-list "${zeros}"
                     --robot.dof-joint-viscous-friction-list "${zeros}") ;;
  refB)       extra=(--command.setup-terms.motion-command.params.motion-config.motion-file
                     "${HOLOSOMA_ROOT}/validation/results/x2_kick2_saturation/refB/fight1_subject3_frames_5000_5241_mj.npz") ;;
  k2only)     extra=(--command.setup-terms.motion-command.params.motion-config.motion-file
                     "${HOLOSOMA_ROOT}/validation/results/x2_kick2_saturation/k2only/fight1_subject3_frames_5000_5241_mj.npz") ;;
  seed2)      extra=(); SEEDS=2 ;;
  *) echo "unknown PILOT ${PILOT}"; exit 1 ;;
esac
h5="offline_data/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_${PILOT}_dataset.h5"
name="x2_ultra_29dof_wbt_lafan_kick2_fast_sac_episode_data_${PILOT}"
[[ "${PILOT}" == "seed2" ]] && name="x2_ultra_29dof_wbt_lafan_kick2_fast_sac_episode_data"   # -> ..._seed2 run
if [[ -f "${h5}" && "${FORCE}" != "1" ]]; then log "[skip] ${h5} exists (FORCE=1 overwrites it)"; exit 0; fi
activate_env
run_seeds "${name}" \
  "x2-ultra-29dof-wbt-lafan-kick2-fast-sac-episode-data" "${extra[@]}" \
  --algo.config.num-learning-iterations "${ITERATIONS}" \
  --algo.config.offline-dataset-path "${h5}"
if [[ -f "${h5}" ]]; then log "[data] $(du -h "${h5}" | cut -f1) ${h5}"; fi
finish
