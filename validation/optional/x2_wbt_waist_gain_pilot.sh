#!/usr/bin/env bash
# Waist-gain pilot for the X2 Ultra kick2 dataset: the FastSAC episode-data collection of
# x2_wbt_fastsac_collect.sh with the waist pitch / roll stiffness lowered from 200 to WAIST_KP.
# With kp = 200 and a 24 N m limit the waist saturates at a 0.12 rad target error, which the policy's
# step-to-step action jitter (~0.12 rad) already reaches (validation/results/x2_kick2_saturation).
# Writes a separate dataset, the default one is left untouched.
#   WAIST_KP=100 bash validation/optional/x2_wbt_waist_gain_pilot.sh
set -euo pipefail
ENTRY="${ENTRY:-src/holosoma/holosoma/train_agent.py}"
FINAL_STEP="${FINAL_STEP:-10000}"
SEEDS="${SEEDS:-1}"
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
WAIST_KP="${WAIST_KP:-100}"
ITERATIONS="${ITERATIONS:-${FINAL_STEP}}"
h5="offline_data/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_waistkp${WAIST_KP%.*}_dataset.h5"
if [[ -f "${h5}" && "${FORCE}" != "1" ]]; then log "[skip] ${h5} exists (FORCE=1 overwrites it)"; exit 0; fi
activate_env
run_seeds "x2_ultra_29dof_wbt_lafan_kick2_fast_sac_episode_data_waistkp${WAIST_KP%.*}" \
  "x2-ultra-29dof-wbt-lafan-kick2-fast-sac-episode-data" \
  --robot.control.stiffness.waist-pitch "${WAIST_KP}" --robot.control.stiffness.waist-roll "${WAIST_KP}" \
  --algo.config.num-learning-iterations "${ITERATIONS}" \
  --algo.config.offline-dataset-path "${h5}"
if [[ -f "${h5}" ]]; then log "[data] $(du -h "${h5}" | cut -f1) ${h5}"; fi
finish
