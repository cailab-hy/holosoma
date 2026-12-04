#!/usr/bin/env bash
# FastSAC episode-data collection of the X2 Ultra offline datasets, one motion after another.
# Same protocol as the G1 datasets: 4096 envs, 256 recorded envs, 10000 iterations (~2.5M transitions).
#   MOTIONS="largebox kick2 dance1" SEEDS=1 bash validation/optional/x2_wbt_fastsac_collect.sh
# A run needs roughly 20 GB of GPU memory (the replay buffer alone is ~15 GB).
#
# Optional start gate:
#   NOT_BEFORE="2026-11-18 04:30"   wait for this wall-clock time (anything `date -d` accepts)
#   WAIT_GPU_IDLE=1                 then wait until no training process runs and the GPU is empty
#   GPU_IDLE_MB=3000                "empty" = less than this much GPU memory in use
#
# The exporter truncates its output file, so a motion whose dataset already exists is skipped
# unless FORCE=1.
set -euo pipefail
ENTRY="${ENTRY:-src/holosoma/holosoma/train_agent.py}"
FINAL_STEP="${FINAL_STEP:-10000}"
SEEDS="${SEEDS:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
MOTIONS="${MOTIONS:-largebox kick2 dance1}"
ITERATIONS="${ITERATIONS:-${FINAL_STEP}}"
NOT_BEFORE="${NOT_BEFORE:-}"
WAIT_GPU_IDLE="${WAIT_GPU_IDLE:-0}"
GPU_IDLE_MB="${GPU_IDLE_MB:-3000}"

if [[ "${SEEDS}" == *" "* ]]; then
  echo "SEEDS must be a single seed: every seed writes the same dataset file"; exit 1
fi

gpu_idle() {
  local used
  if pgrep -f 'holosoma/(offline_)?train_agent\.py' > /dev/null; then return 1; fi
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)"
  [[ "${used}" -lt "${GPU_IDLE_MB}" ]]
}

if [[ -n "${NOT_BEFORE}" && "${DRY_RUN}" != "1" ]]; then
  target="$(date -d "${NOT_BEFORE}" +%s)"
  log "waiting until $(date -d "@${target}" '+%F %H:%M')"
  while [[ "$(date +%s)" -lt "${target}" ]]; do sleep 60; done
fi
if [[ "${WAIT_GPU_IDLE}" == "1" && "${DRY_RUN}" != "1" ]]; then
  log "waiting for an idle GPU (no training process, < ${GPU_IDLE_MB} MiB in use)"
  # two consecutive idle checks, so the gap between two runs of a lane does not count
  until gpu_idle && sleep 90 && gpu_idle; do sleep 60; done
  log "GPU is idle"
fi

activate_env
for motion in ${MOTIONS}; do
  case "${motion}" in
    largebox) name="x2_ultra_29dof_wbt_fast_sac_episode_data"
              exp="x2-ultra-29dof-wbt-fast-sac-episode-data"
              h5="offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5" ;;
    kick2)    name="x2_ultra_29dof_wbt_lafan_kick2_fast_sac_episode_data"
              exp="x2-ultra-29dof-wbt-lafan-kick2-fast-sac-episode-data"
              h5="offline_data/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5" ;;
    dance1)   name="x2_ultra_29dof_wbt_lafan_dance1_fast_sac_episode_data"
              exp="x2-ultra-29dof-wbt-lafan-dance1-fast-sac-episode-data"
              h5="offline_data/x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5" ;;
    *) echo "unknown motion ${motion}"; exit 1 ;;
  esac
  if [[ -f "${h5}" && "${FORCE}" != "1" ]]; then
    log "[skip] ${motion}: ${h5} exists (FORCE=1 overwrites it)"
    continue
  fi
  run_seeds "${name}" "${exp}" \
    --algo.config.num-learning-iterations "${ITERATIONS}" \
    --algo.config.offline-dataset-path "${h5}"
  if [[ -f "${h5}" ]]; then log "[data] ${motion}: $(du -h "${h5}" | cut -f1) ${h5}"; fi
done
finish
